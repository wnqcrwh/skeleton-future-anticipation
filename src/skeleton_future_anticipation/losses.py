from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .parts import anatomical_edges, coco17_parts, part_membership_matrix
from .temporal import bounded_interpolation_valid, interpolate_missing


def future_3d_onset_target(
    pose3d: torch.Tensor,
    valid3d: torch.Tensor | None,
    membership: torch.Tensor,
    *,
    num_steps: int,
    search_start_index: torch.Tensor | None = None,
    threshold_z: float = 3.0,
    fps: float = 30.0,
    min_motion_speed: float = 0.05,
    min_duration_seconds: float = 0.1,
    max_root_gap_seconds: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract robust local-part and global-root onset events from future 3D pose."""

    if pose3d.ndim != 4 or pose3d.shape[2:] != (17, 3):
        raise ValueError("pose3d must have shape [B, T, 17, 3] in COCO-17 order")
    if not pose3d.is_floating_point():
        raise ValueError("pose3d must be floating point")
    if membership.ndim != 2 or not membership.shape[0]:
        raise ValueError("membership must have shape [P, 17]")
    if pose3d.shape[2] != membership.shape[1]:
        raise ValueError("pose3d joint count does not match part membership")
    if valid3d is None:
        valid3d = torch.isfinite(pose3d).all(dim=-1)
    if valid3d.shape != pose3d.shape[:-1]:
        raise ValueError("valid3d must have shape [B, T, 17]")
    if valid3d.dtype != torch.bool:
        raise ValueError("valid3d must be boolean")
    if pose3d.shape[1] < 3:
        raise ValueError("pose3d must contain at least three frames")
    numeric_options = (
        threshold_z,
        fps,
        min_motion_speed,
        min_duration_seconds,
        max_root_gap_seconds,
    )
    if not all(math.isfinite(value) for value in numeric_options):
        raise ValueError("teacher timing and motion thresholds must be finite")
    if num_steps < 2 or threshold_z <= 0 or fps <= 0:
        raise ValueError("num_steps, threshold_z, and fps must be positive")
    if min_motion_speed < 0 or min_duration_seconds <= 0 or max_root_gap_seconds < 0:
        raise ValueError("motion threshold and duration are invalid")
    if search_start_index is None:
        raise ValueError("search_start_index is required")

    valid = valid3d.to(device=pose3d.device, dtype=torch.bool)
    valid = valid & torch.isfinite(pose3d).all(dim=-1)
    coordinates = torch.where(valid[..., None], torch.nan_to_num(pose3d), 0)

    def center(joints: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        weights = valid[:, :, joints, None].to(pose3d.dtype)
        denominator = weights.sum(dim=2, keepdim=True)
        value = (coordinates[:, :, joints] * weights).sum(dim=2, keepdim=True)
        return value / denominator.clamp_min(1), denominator > 0

    hip_center, _ = center((11, 12))
    shoulder_center, _ = center((5, 6))
    all_center, all_valid = center(tuple(range(pose3d.shape[2])))
    hip_valid = (valid[:, :, 11] & valid[:, :, 12])[..., None, None]
    shoulder_valid = (valid[:, :, 5] & valid[:, :, 6])[..., None, None]
    hip_center = hip_center[:, :, 0]
    shoulder_center = shoulder_center[:, :, 0]
    all_center = all_center[:, :, 0]
    hip_valid = hip_valid[:, :, 0, 0]
    shoulder_valid = shoulder_valid[:, :, 0, 0]
    all_valid = all_valid[:, :, 0, 0]
    hip_coverage = hip_valid.sum(dim=1)
    shoulder_coverage = shoulder_valid.sum(dim=1)
    use_hip = (hip_coverage > 0) & (2 * hip_coverage >= shoulder_coverage)
    use_shoulder = ~use_hip & (shoulder_coverage > 0)
    reliable_reference = use_hip | use_shoulder
    root_source = torch.where(
        use_hip[:, None, None],
        hip_center,
        torch.where(use_shoulder[:, None, None], shoulder_center, all_center),
    )
    root_source_valid = torch.where(
        use_hip[:, None],
        hip_valid,
        torch.where(use_shoulder[:, None], shoulder_valid, all_valid),
    )
    has_root = root_source_valid.any(dim=1)
    root_source = torch.where(
        has_root[:, None, None], root_source, torch.zeros_like(root_source)
    )
    root_fill_valid = root_source_valid | ~has_root[:, None]
    root = interpolate_missing(root_source, root_fill_valid)
    max_root_gap_frames = round(max_root_gap_seconds * fps)
    root_supported = bounded_interpolation_valid(
        root_source_valid, max_root_gap_frames
    )
    valid = valid & root_supported[:, :, None] & reliable_reference[:, None, None]

    shoulder_width = (coordinates[:, :, 5] - coordinates[:, :, 6]).norm(dim=-1)
    hip_width = (coordinates[:, :, 11] - coordinates[:, :, 12]).norm(dim=-1)
    shoulder_pair = valid[:, :, 5] & valid[:, :, 6]
    hip_pair = valid[:, :, 11] & valid[:, :, 12]
    shoulder_coverage = shoulder_pair.sum(dim=1)
    hip_coverage = hip_pair.sum(dim=1)
    use_shoulder_scale = (shoulder_coverage > 0) & (
        2 * shoulder_coverage >= hip_coverage
    )
    canonical_width = torch.where(
        use_shoulder_scale[:, None], shoulder_width, hip_width
    )
    canonical_width_valid = torch.where(
        use_shoulder_scale[:, None], shoulder_pair, hip_pair
    )
    widths = torch.where(canonical_width_valid, canonical_width, torch.nan)
    scale = torch.nanmedian(widths, dim=1).values
    scale = torch.nan_to_num(scale, nan=1.0).clamp_min(1e-4)
    normalized = (coordinates - root[:, :, None]) / scale[:, None, None, None]
    root_normalized = root / scale[:, None, None]

    smooth_frames = min(pose3d.shape[1], max(3, round(0.1 * fps)))
    if smooth_frames % 2 == 0:
        smooth_frames -= 1

    def smooth(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, steps, nodes, channels = values.shape
        flattened = (values * mask[..., None]).permute(0, 2, 3, 1)
        flattened = flattened.reshape(batch_size * nodes * channels, 1, steps)
        counts = mask.permute(0, 2, 1).reshape(batch_size * nodes, 1, steps)
        counts = counts.repeat_interleave(channels, dim=0).to(values.dtype)
        numerator = F.avg_pool1d(
            flattened, smooth_frames, stride=1, padding=smooth_frames // 2
        )
        denominator = F.avg_pool1d(
            counts, smooth_frames, stride=1, padding=smooth_frames // 2
        )
        result = numerator / denominator.clamp_min(1 / smooth_frames)
        return result.reshape(batch_size, nodes, channels, steps).permute(0, 3, 1, 2)

    normalized = smooth(normalized, valid)
    root_frame_valid = all_valid & root_supported & reliable_reference[:, None]
    root_normalized = smooth(
        root_normalized[:, :, None], root_frame_valid[:, :, None]
    )[:, :, 0]

    velocity = torch.zeros_like(normalized)
    velocity[:, 1:] = (normalized[:, 1:] - normalized[:, :-1]) * fps
    velocity_valid = torch.zeros_like(valid)
    velocity_valid[:, 1:] = valid[:, 1:] & valid[:, :-1]
    batch, source_steps = pose3d.shape[:2]
    search_start_index = search_start_index.reshape(-1).to(
        device=pose3d.device, dtype=pose3d.dtype
    )
    if search_start_index.shape[0] != batch:
        raise ValueError("search_start_index must contain one value per sample")
    if not torch.isfinite(search_start_index).all():
        raise ValueError("search_start_index is outside the teacher timeline")
    rounded_search_start = search_start_index.round()
    if (search_start_index != rounded_search_start).any():
        raise ValueError("search_start_index must contain integer frame indices")
    search_start_frames = rounded_search_start.long()
    if (
        (search_start_frames < 1) | (search_start_frames >= source_steps - 1)
    ).any():
        raise ValueError("search_start_index is outside the teacher timeline")

    boundary_joint_valid = velocity_valid[
        torch.arange(batch, device=pose3d.device), search_start_frames
    ]
    fixed_membership = membership.to(device=pose3d.device, dtype=torch.bool)[None]
    fixed_membership = fixed_membership & boundary_joint_valid[:, None]
    weights = fixed_membership[:, None].to(pose3d.dtype).expand(
        -1, source_steps, -1, -1
    )
    denominator = weights.sum(dim=-1)
    part_velocity = torch.einsum("btpv,btvc->btpc", weights, velocity)
    part_velocity = part_velocity / denominator.clamp_min(1)[..., None]
    part_valid = (~fixed_membership[:, None] | velocity_valid[:, :, None]).all(dim=-1)
    part_valid = part_valid & fixed_membership.any(dim=-1)[:, None]
    part_position = torch.einsum("btpv,btvc->btpc", weights, normalized)
    part_position = part_position / denominator.clamp_min(1)[..., None]
    relative_position = normalized[:, :, None] - part_position[:, :, :, None]
    relative_velocity = velocity[:, :, None] - part_velocity[:, :, :, None]
    deformation = torch.einsum(
        "btpv,btpvi,btpvj->btpij",
        weights,
        relative_position,
        relative_velocity,
    )
    deformation = deformation / denominator.clamp_min(1)[..., None, None]
    internal_speed = torch.einsum(
        "btpv,btpv->btp", weights, relative_velocity.square().sum(dim=-1)
    )
    internal_speed = (internal_speed / denominator.clamp_min(1)).sqrt()
    part_motion = torch.cat(
        (part_velocity, deformation.flatten(-2), internal_speed[..., None]), dim=-1
    )

    root_velocity = torch.zeros_like(root_normalized)
    root_velocity[:, 1:] = (
        root_normalized[:, 1:] - root_normalized[:, :-1]
    ) * fps
    root_velocity_valid = torch.zeros_like(root_frame_valid)
    root_velocity_valid[:, 1:] = (
        root_frame_valid[:, 1:] & root_frame_valid[:, :-1]
    )
    root_motion = F.pad(root_velocity[:, :, None], (0, part_motion.shape[-1] - 3))
    motion_descriptor = torch.cat((part_motion, root_motion), dim=2)
    motion_valid = torch.cat((part_valid, root_velocity_valid[..., None]), dim=-1)

    source_time = torch.arange(
        source_steps, device=pose3d.device, dtype=pose3d.dtype
    )[None]
    source_bins = (
        (source_time - search_start_frames[:, None]).clamp_min(0)
        * (num_steps - 1)
        / (source_steps - 1 - search_start_frames)[:, None]
    ).round().long()
    searchable = source_time >= search_start_frames[:, None]
    censored = ((~motion_valid) & searchable[:, :, None]).long().cumsum(dim=1) > 0
    source_time_valid = motion_valid & searchable[:, :, None] & ~censored
    sustained_frames = max(2, math.ceil(min_duration_seconds * fps))
    confirmable_onset = torch.zeros_like(source_time_valid)
    if sustained_frames <= source_steps:
        confirmable_onset[:, : source_steps - sustained_frames + 1] = (
            source_time_valid.unfold(1, sustained_frames, 1).all(dim=-1)
        )
    last_valid_bin = torch.where(
        confirmable_onset,
        source_bins[:, :, None],
        torch.full_like(source_bins[:, :, None], -1),
    ).amax(dim=1)
    time_ids = torch.arange(num_steps, device=pose3d.device)[None, :, None]
    time_valid = (last_valid_bin[:, None] >= 0) & (
        time_ids <= last_valid_bin[:, None]
    )

    onset_bins = torch.zeros(
        batch, membership.shape[0] + 1, device=pose3d.device, dtype=torch.long
    )
    event_observed = torch.zeros_like(onset_bins, dtype=torch.bool)
    supervision_valid = torch.zeros_like(onset_bins, dtype=torch.bool)
    minimum_baseline = max(4, math.ceil(0.15 * fps), sustained_frames + 1)
    for sample in range(batch):
        search_start = int(search_start_frames[sample].item())
        for part in range(membership.shape[0] + 1):
            baseline_valid = torch.where(motion_valid[sample, :search_start, part])[0]
            confirmable_frames = torch.where(
                confirmable_onset[sample, search_start:, part]
            )[0]
            if (
                baseline_valid.numel() < minimum_baseline
                or not confirmable_frames.numel()
                or not time_valid[sample, :, part].any()
            ):
                continue
            supervision_valid[sample, part] = True
            baseline_motion = motion_descriptor[sample, baseline_valid, part]
            baseline_center = torch.quantile(baseline_motion, 0.5, dim=0)
            motion_change = (
                motion_descriptor[sample, :, part] - baseline_center
            ).norm(dim=-1)
            baseline_change = motion_change[baseline_valid]
            median = torch.quantile(baseline_change, 0.5)
            mad = torch.quantile((baseline_change - median).abs(), 0.5)
            threshold = torch.maximum(
                median + threshold_z * 1.4826 * mad,
                torch.as_tensor(min_motion_speed, device=pose3d.device),
            )
            active = (
                (motion_change > threshold)
                & motion_valid[sample, :, part]
            )
            if active.numel() < sustained_frames:
                continue
            sustained = active.unfold(0, sustained_frames, 1).all(dim=-1)
            candidate_time = torch.arange(sustained.shape[0], device=pose3d.device)
            candidates = torch.where(
                sustained
                & (candidate_time >= search_start)
                & confirmable_onset[sample, : sustained.shape[0], part]
            )[0]
            if candidates.numel():
                event_bin = source_bins[sample, candidates[0]]
                if time_valid[sample, event_bin, part]:
                    onset_bins[sample, part] = event_bin
                    event_observed[sample, part] = True

    return (
        onset_bins.detach(),
        event_observed.detach(),
        time_valid.detach(),
        supervision_valid.detach(),
    )


class SkeletonFutureLoss(nn.Module):
    def __init__(
        self,
        *,
        skeleton_weight: float = 0.3,
        view_weight: float = 0.2,
        transition_weight: float = 0.1,
        order_weight: float = 0.05,
        hierarchy_weight: float = 0.05,
        smoothness_weight: float = 0.02,
        onset_threshold_z: float = 3.0,
        teacher_fps: float = 30.0,
        onset_min_speed: float = 0.05,
        onset_min_duration: float = 0.1,
        max_root_gap_seconds: float = 0.2,
    ) -> None:
        super().__init__()
        loss_weights = (
            skeleton_weight,
            view_weight,
            transition_weight,
            order_weight,
            hierarchy_weight,
            smoothness_weight,
        )
        if not all(math.isfinite(weight) and weight >= 0 for weight in loss_weights):
            raise ValueError("loss weights must be finite and non-negative")
        teacher_options = (
            onset_threshold_z,
            teacher_fps,
            onset_min_speed,
            onset_min_duration,
            max_root_gap_seconds,
        )
        if not all(math.isfinite(value) for value in teacher_options):
            raise ValueError("teacher timing and motion thresholds must be finite")
        if onset_threshold_z <= 0 or teacher_fps <= 0:
            raise ValueError("onset_threshold_z and teacher_fps must be positive")
        if onset_min_speed < 0 or onset_min_duration <= 0 or max_root_gap_seconds < 0:
            raise ValueError("teacher motion threshold and duration are invalid")
        self.skeleton_weight = skeleton_weight
        self.view_weight = view_weight
        self.transition_weight = transition_weight
        self.order_weight = order_weight
        self.hierarchy_weight = hierarchy_weight
        self.smoothness_weight = smoothness_weight
        self.onset_threshold_z = onset_threshold_z
        self.teacher_fps = teacher_fps
        self.onset_min_speed = onset_min_speed
        self.onset_min_duration = onset_min_duration
        self.max_root_gap_seconds = max_root_gap_seconds
        selected_parts = coco17_parts()
        self.register_buffer(
            "membership",
            part_membership_matrix(selected_parts, 17),
            persistent=False,
        )
        self.register_buffer(
            "hierarchy_edges",
            torch.tensor(
                anatomical_edges(selected_parts, include_root=True), dtype=torch.long
            ),
            persistent=False,
        )

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: torch.Tensor,
        *,
        future_pose3d: torch.Tensor | None = None,
        future_pose3d_valid: torch.Tensor | None = None,
        future_pose3d_search_start_index: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        pose_teacher_weights = (
            self.transition_weight,
            self.order_weight,
            self.hierarchy_weight,
        )
        if future_pose3d is None:
            if future_pose3d_valid is not None or future_pose3d_search_start_index is not None:
                raise ValueError("3D teacher metadata requires future_pose3d")
            if any(weight > 0 for weight in pose_teacher_weights):
                raise ValueError(
                    "future_pose3d is required while transition/order/hierarchy losses are enabled"
                )
        if self.view_weight > 0 and "teacher_view" not in outputs:
            raise ValueError("teacher_view is required while future-view loss is enabled")

        final = F.cross_entropy(outputs["logits"], targets, label_smoothing=0.1)
        skeleton = F.cross_entropy(outputs["skeleton_logits"], targets, label_smoothing=0.1)
        view = outputs["predicted_view"].sum() * 0
        view_supervised_samples = torch.zeros(
            (), device=outputs["logits"].device, dtype=torch.long
        )
        if self.view_weight > 0:
            view_per_sample = 1 - F.cosine_similarity(
                outputs["predicted_view"], outputs["teacher_view"], dim=-1
            )
            teacher_view_valid = outputs.get(
                "teacher_view_valid", torch.ones_like(view_per_sample, dtype=torch.bool)
            ).to(device=view_per_sample.device, dtype=torch.bool)
            view_supervised_samples = teacher_view_valid.sum()
            view = (view_per_sample * teacher_view_valid).sum()
            view = view / teacher_view_valid.sum().clamp_min(1)

        body_centers = outputs["body_centers"]
        object_centers = outputs["object_centers"]
        smooth_steps = min(body_centers.shape[1], object_centers.shape[1])
        smoothness = (body_centers.sum() + object_centers.sum()) * 0
        if smooth_steps >= 3:
            body_centers = F.interpolate(
                body_centers.transpose(1, 2),
                size=smooth_steps,
                mode="linear",
                align_corners=True,
            ).transpose(1, 2)
            object_centers = F.interpolate(
                object_centers.transpose(1, 2),
                size=smooth_steps,
                mode="linear",
                align_corners=True,
            ).transpose(1, 2)
            body_valid = outputs.get(
                "body_route_supported", outputs["body_route_valid"]
            )
            body_valid = F.interpolate(
                body_valid[:, None].to(body_centers.dtype),
                size=smooth_steps,
                mode="linear",
                align_corners=True,
            )[:, 0] > 1 - 1e-6
            body_curve = (
                body_centers[:, 2:]
                - 2 * body_centers[:, 1:-1]
                + body_centers[:, :-2]
            )
            body_curve_valid = (
                body_valid[:, 2:] & body_valid[:, 1:-1] & body_valid[:, :-2]
            )
            body_smooth = (body_curve.square().sum(dim=-1) * body_curve_valid).sum()
            body_smooth = body_smooth / body_curve_valid.sum().clamp_min(1)
            object_curve = (
                object_centers[:, 2:]
                - 2 * object_centers[:, 1:-1]
                + object_centers[:, :-2]
            )
            object_smooth = object_curve.square().sum(dim=-1).mean()
            smoothness = body_smooth + object_smooth

        hazard_logits = outputs["future_hazard_logits"]
        expected_parts = self.membership.shape[0] + 1
        if hazard_logits.ndim != 3 or hazard_logits.shape[-1] != expected_parts:
            raise ValueError(
                "future_hazard_logits must match the loss parts plus the root token"
            )
        zero = hazard_logits.sum() * 0
        transition = zero
        order = zero
        hierarchy = zero
        transition_supervised_parts = torch.zeros(
            (), device=hazard_logits.device, dtype=torch.long
        )
        order_supervised_pairs = transition_supervised_parts.clone()
        hierarchy_supervised_edges = transition_supervised_parts.clone()
        if future_pose3d is not None and any(weight > 0 for weight in pose_teacher_weights):
            with torch.no_grad():
                onset_bins, event_observed, time_valid, supervision_valid = (
                    future_3d_onset_target(
                        future_pose3d,
                        future_pose3d_valid,
                        self.membership,
                        num_steps=hazard_logits.shape[1],
                        search_start_index=future_pose3d_search_start_index,
                        threshold_z=self.onset_threshold_z,
                        fps=self.teacher_fps,
                        min_motion_speed=self.onset_min_speed,
                        min_duration_seconds=self.onset_min_duration,
                        max_root_gap_seconds=self.max_root_gap_seconds,
                    )
                )
            onset_bins = onset_bins.to(hazard_logits.device)
            event_observed = event_observed.to(hazard_logits.device)
            time_valid = time_valid.to(hazard_logits.device)
            supervision_valid = supervision_valid.to(hazard_logits.device)
            transition_supervised_parts = supervision_valid.sum()
            event_targets = torch.zeros_like(hazard_logits)
            event_targets.scatter_(
                1,
                onset_bins[:, None],
                event_observed[:, None].to(hazard_logits.dtype),
            )
            time_ids = torch.arange(
                hazard_logits.shape[1], device=hazard_logits.device
            )[None, :, None]
            last_valid = (time_ids * time_valid).amax(dim=1)
            risk_end = torch.where(event_observed, onset_bins, last_valid)
            at_risk = time_valid & (time_ids <= risk_end[:, None])
            at_risk = at_risk & supervision_valid[:, None]
            survival_nll = F.binary_cross_entropy_with_logits(
                hazard_logits, event_targets, reduction="none"
            )
            transition_per_part = (survival_nll * at_risk).sum(dim=1)
            transition = (transition_per_part * supervision_valid).sum()
            transition = transition / supervision_valid.sum().clamp_min(1)

            student_time = outputs["expected_transition_phase"]
            teacher_time = onset_bins.to(hazard_logits.dtype) / max(
                hazard_logits.shape[1] - 1, 1
            )
            student_order = student_time[:, :, None] - student_time[:, None, :]
            teacher_order = teacher_time[:, :, None] - teacher_time[:, None, :]
            pair_weight = event_observed[:, :, None] & event_observed[:, None, :]
            pair_weight = pair_weight * (
                1
                - torch.eye(
                    pair_weight.shape[-1],
                    device=pair_weight.device,
                    dtype=hazard_logits.dtype,
                )[None]
            )
            order_supervised_pairs = torch.triu(
                pair_weight.to(torch.bool), diagonal=1
            ).sum()
            order_error = F.smooth_l1_loss(
                student_order, teacher_order, reduction="none"
            )
            order = (order_error * pair_weight).sum() / pair_weight.sum().clamp_min(1)

            if self.hierarchy_edges.numel():
                parent, child = self.hierarchy_edges.unbind(dim=1)
                edge_valid = event_observed[:, parent] & event_observed[:, child]
                hierarchy_supervised_edges = edge_valid.sum()
                student_delta = student_time[:, child] - student_time[:, parent]
                teacher_delta = teacher_time[:, child] - teacher_time[:, parent]
                edge_error = F.smooth_l1_loss(
                    student_delta, teacher_delta, reduction="none"
                )
                hierarchy = (edge_error * edge_valid).sum()
                hierarchy = hierarchy / edge_valid.sum().clamp_min(1)

        total = (
            final
            + self.skeleton_weight * skeleton
            + self.view_weight * view
            + self.transition_weight * transition
            + self.order_weight * order
            + self.hierarchy_weight * hierarchy
            + self.smoothness_weight * smoothness
        )
        return {
            "loss": total,
            "final": final,
            "skeleton": skeleton,
            "view": view,
            "transition": transition,
            "order": order,
            "hierarchy": hierarchy,
            "smoothness": smoothness,
            "view_supervised_samples": view_supervised_samples,
            "transition_supervised_parts": transition_supervised_parts,
            "order_supervised_pairs": order_supervised_pairs,
            "hierarchy_supervised_edges": hierarchy_supervised_edges,
        }
