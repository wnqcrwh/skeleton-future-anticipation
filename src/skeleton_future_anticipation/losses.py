from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from .parts import PartDefinition, anatomical_edges, coco17_parts, part_membership_matrix
from .temporal import bounded_interpolation_valid, interpolate_missing


def distributed_masked_mean_for_backward(
    local_sum: torch.Tensor,
    local_count: torch.Tensor,
    *,
    enabled: bool,
) -> torch.Tensor:
    """Normalize DDP gradients by the global valid count without syncing numerators."""

    count = local_count.to(device=local_sum.device, dtype=local_sum.dtype).detach()
    if not enabled or not dist.is_available() or not dist.is_initialized():
        return local_sum / count.clamp_min(1)
    global_count = count.clone()
    dist.all_reduce(global_count)
    if float(global_count) <= 0:
        return local_sum * 0
    return local_sum * dist.get_world_size() / global_count


def active_hand_teacher(
    pose2d: torch.Tensor,
    valid2d: torch.Tensor,
    search_start_index: torch.Tensor,
    *,
    temperature: float,
    max_gap_frames: int = 1,
    minimum_pairs: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Root-relative, scale-normalized future wrist-motion teacher."""

    if pose2d.ndim != 4 or pose2d.shape[-2:] != (17, 2):
        raise ValueError("future hand teacher pose must have shape [B,T,17,2]")
    if valid2d.shape != pose2d.shape[:-1] or valid2d.dtype != torch.bool:
        raise ValueError("future hand teacher validity must be boolean [B,T,17]")
    if minimum_pairs < 1:
        raise ValueError("minimum_pairs must be positive")
    valid = valid2d & torch.isfinite(pose2d).all(dim=-1)
    hip_valid = valid[..., 11] & valid[..., 12]
    shoulder_valid = valid[..., 5] & valid[..., 6]
    hip_root = (pose2d[..., 11, :] + pose2d[..., 12, :]) / 2
    shoulder_root = (pose2d[..., 5, :] + pose2d[..., 6, :]) / 2
    use_hips = hip_valid.sum(dim=1) >= shoulder_valid.sum(dim=1)
    root = torch.where(use_hips[:, None, None], hip_root, shoulder_root)
    root_valid = torch.where(use_hips[:, None], hip_valid, shoulder_valid)
    hip_scale = (pose2d[..., 11, :] - pose2d[..., 12, :]).norm(dim=-1)
    shoulder_scale = (pose2d[..., 5, :] - pose2d[..., 6, :]).norm(dim=-1)
    hip_scale_valid = hip_valid & torch.isfinite(hip_scale) & (hip_scale > 1e-8)
    shoulder_scale_valid = (
        shoulder_valid & torch.isfinite(shoulder_scale) & (shoulder_scale > 1e-8)
    )
    scale = torch.where(use_hips[:, None], hip_scale, shoulder_scale)
    scale_valid = torch.where(use_hips[:, None], hip_scale_valid, shoulder_scale_valid)
    anchor_valid = root_valid & scale_valid
    has_anchor = anchor_valid.any(dim=1)
    safe_valid = anchor_valid.clone()
    safe_valid[~has_anchor, 0] = True
    root = torch.where(anchor_valid[..., None], root, torch.zeros_like(root))
    scale = torch.where(anchor_valid, scale, torch.ones_like(scale))
    root = interpolate_missing(root, safe_valid)
    scale = interpolate_missing(scale[..., None], safe_valid)[..., 0]
    anchor_supported = bounded_interpolation_valid(safe_valid, max_gap_frames) & has_anchor[:, None]
    relative = (pose2d[..., (9, 10), :] - root[..., None, :]) / scale.clamp_min(1e-8)[
        ..., None, None
    ]
    wrist_valid = valid[..., (9, 10)] & anchor_supported[..., None]
    pair_valid = wrist_valid[:, 1:] & wrist_valid[:, :-1]
    time_ids = torch.arange(pose2d.shape[1] - 1, device=pose2d.device)[None, :, None]
    search_start = search_start_index.to(pose2d.device).reshape(-1, 1, 1)
    pair_valid &= time_ids >= search_start
    displacement = (relative[:, 1:] - relative[:, :-1]).norm(dim=-1)
    pair_count = pair_valid.sum(dim=1)
    motion = (torch.nan_to_num(displacement) * pair_valid).sum(dim=1) / pair_count.clamp_min(1)
    hand_valid = pair_count >= minimum_pairs
    sample_valid = hand_valid.all(dim=-1)
    logits = (motion / temperature).masked_fill(~hand_valid, -torch.inf)
    logits = torch.where(sample_valid[:, None], logits, torch.zeros_like(logits))
    return logits.softmax(dim=-1), sample_valid


def canonical_curve_statistics(
    values: torch.Tensor,
    valid: torch.Tensor | None = None,
    *,
    num_steps: int = 16,
    max_gap_frames: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resample a trajectory before measuring second-difference energy."""

    if values.ndim < 3 or values.shape[1] < 1 or num_steps < 3 or max_gap_frames < 0:
        raise ValueError("curve values must be [B,T,...] and num_steps must be at least 3")
    batch, steps = values.shape[:2]
    if valid is None:
        source_valid = torch.ones(batch, steps, device=values.device, dtype=torch.bool)
    else:
        if valid.shape != values.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("curve validity must be boolean [B,T]")
        source_valid = valid
    source_supported = bounded_interpolation_valid(source_valid, max_gap_frames)
    has_valid = source_valid.any(dim=1)
    safe_valid = source_valid.clone()
    safe_valid[~has_valid, 0] = True
    flattened = values.reshape(batch, steps, -1)
    flattened = torch.where(source_valid[..., None], flattened, torch.zeros_like(flattened))
    flattened = interpolate_missing(flattened, safe_valid)

    if steps == 1:
        resampled = flattened.expand(-1, num_steps, -1)
        curve_valid = source_supported.expand(-1, num_steps)
    else:
        slopes = torch.empty_like(flattened)
        if steps == 2:
            slopes[:] = flattened[:, 1:] - flattened[:, :1]
        else:
            slopes[:, 1:-1] = (flattened[:, 2:] - flattened[:, :-2]) / 2
            slopes[:, 0] = (-3 * flattened[:, 0] + 4 * flattened[:, 1] - flattened[:, 2]) / 2
            slopes[:, -1] = (
                3 * flattened[:, -1] - 4 * flattened[:, -2] + flattened[:, -3]
            ) / 2
        positions = torch.linspace(
            0,
            steps - 1,
            num_steps,
            device=values.device,
            dtype=values.dtype,
        )
        left = positions.floor().long()
        right = (left + 1).clamp_max(steps - 1)
        offset = (positions - left).reshape(1, num_steps, 1)
        left_values = flattened.index_select(1, left)
        right_values = flattened.index_select(1, right)
        left_slopes = slopes.index_select(1, left)
        right_slopes = slopes.index_select(1, right)
        resampled = (
            (2 * offset**3 - 3 * offset**2 + 1) * left_values
            + (offset**3 - 2 * offset**2 + offset) * left_slopes
            + (-2 * offset**3 + 3 * offset**2) * right_values
            + (offset**3 - offset**2) * right_slopes
        )
        curve_valid = source_supported.index_select(1, left) & source_supported.index_select(
            1, right
        )
    second_difference = resampled[:, 2:] - 2 * resampled[:, 1:-1] + resampled[:, :-2]
    second_valid = curve_valid[:, 2:] & curve_valid[:, 1:-1] & curve_valid[:, :-2]
    energy = second_difference.square().sum(dim=-1)
    return (energy * second_valid).sum(), second_valid.sum()


def _search_relative_bins(
    source_steps: int,
    search_start_frames: torch.Tensor,
    num_steps: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    source_ids = torch.arange(source_steps, device=device, dtype=dtype)[None]
    offsets = (source_ids - search_start_frames[:, None]).clamp_min(0)
    spans = (source_steps - 1 - search_start_frames).clamp_min(1)
    return (offsets * (num_steps - 1) / spans[:, None]).round().long()


def _future_2d_pose_target(
    pose2d: torch.Tensor,
    valid2d: torch.Tensor | None,
    *,
    num_steps: int,
    search_start_index: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if pose2d.ndim != 4 or pose2d.shape[-2:] != (17, 2):
        raise ValueError("future_pose2d must have shape [B, T, 17, 2]")
    if valid2d is None:
        valid2d = torch.isfinite(pose2d).all(dim=-1)
    if valid2d.shape != pose2d.shape[:-1] or valid2d.dtype != torch.bool:
        raise ValueError("future_pose2d_valid must be boolean with shape [B, T, 17]")
    batch, source_steps = pose2d.shape[:2]
    search_frames = (
        search_start_index.reshape(-1).to(device=pose2d.device, dtype=pose2d.dtype).round().long()
    )
    if (
        search_frames.shape[0] != batch
        or ((search_frames < 0) | (search_frames > source_steps - 1)).any()
    ):
        raise ValueError("future_pose2d_search_start_index is outside the teacher timeline")
    source_bins = _search_relative_bins(
        source_steps,
        search_frames,
        num_steps,
        device=pose2d.device,
        dtype=pose2d.dtype,
    )
    searchable = torch.arange(source_steps, device=pose2d.device)[None] >= search_frames[:, None]
    valid = valid2d.to(device=pose2d.device) & torch.isfinite(pose2d).all(dim=-1)
    valid = valid & searchable[:, :, None]
    coordinates = torch.where(valid[..., None], torch.nan_to_num(pose2d), 0)
    target = torch.zeros(batch, num_steps, 17, 2, device=pose2d.device, dtype=pose2d.dtype)
    counts = torch.zeros(batch, num_steps, 17, device=pose2d.device, dtype=pose2d.dtype)
    target.scatter_add_(
        1,
        source_bins[:, :, None, None].expand(-1, -1, 17, 2),
        coordinates,
    )
    counts.scatter_add_(1, source_bins[:, :, None].expand(-1, -1, 17), valid.to(pose2d.dtype))
    target = target / counts.clamp_min(1)[..., None]
    return target, counts > 0


def _interpolate_short_joint_gaps(
    coordinates: torch.Tensor,
    valid: torch.Tensor,
    max_gap_frames: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fill only bounded per-joint gaps before any velocity or binning operation."""

    batch, steps, joints, channels = coordinates.shape
    flat_coordinates = coordinates.permute(0, 2, 1, 3).reshape(batch * joints, steps, channels)
    flat_valid = valid.permute(0, 2, 1).reshape(batch * joints, steps)
    supported = bounded_interpolation_valid(flat_valid, max_gap_frames)
    safe_valid = flat_valid | ~flat_valid.any(dim=1, keepdim=True)
    interpolated = interpolate_missing(flat_coordinates, safe_valid)
    interpolated = torch.where(supported[..., None], interpolated, torch.zeros_like(interpolated))
    return (
        interpolated.reshape(batch, joints, steps, channels).permute(0, 2, 1, 3),
        supported.reshape(batch, joints, steps).permute(0, 2, 1),
    )


def future_3d_onset_target(
    pose3d: torch.Tensor,
    valid3d: torch.Tensor | None,
    membership: torch.Tensor,
    *,
    num_steps: int,
    boundary_index: torch.Tensor | None = None,
    search_start_index: torch.Tensor | None = None,
    threshold_z: float = 3.0,
    fps: float = 30.0,
    min_motion_speed: float = 0.05,
    min_duration_seconds: float = 0.1,
    max_joint_gap_seconds: float = 0.1,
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
        max_joint_gap_seconds,
        max_root_gap_seconds,
    )
    if not all(math.isfinite(value) for value in numeric_options):
        raise ValueError("teacher timing and motion thresholds must be finite")
    if num_steps < 2 or threshold_z <= 0 or fps <= 0:
        raise ValueError("num_steps, threshold_z, and fps must be positive")
    if (
        min_motion_speed < 0
        or min_duration_seconds <= 0
        or max_joint_gap_seconds < 0
        or max_root_gap_seconds < 0
    ):
        raise ValueError("motion threshold and duration are invalid")
    if boundary_index is None or search_start_index is None:
        raise ValueError("boundary_index and search_start_index are required")

    valid = valid3d.to(device=pose3d.device, dtype=torch.bool)
    valid = valid & torch.isfinite(pose3d).all(dim=-1)
    coordinates = torch.where(valid[..., None], torch.nan_to_num(pose3d), 0)
    coordinates, valid = _interpolate_short_joint_gaps(
        coordinates,
        valid,
        round(max_joint_gap_seconds * fps),
    )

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
    root_source = torch.where(has_root[:, None, None], root_source, torch.zeros_like(root_source))
    root_fill_valid = root_source_valid | ~has_root[:, None]
    root = interpolate_missing(root_source, root_fill_valid)
    max_root_gap_frames = round(max_root_gap_seconds * fps)
    root_supported = bounded_interpolation_valid(root_source_valid, max_root_gap_frames)
    valid = valid & root_supported[:, :, None] & reliable_reference[:, None, None]

    shoulder_width = (coordinates[:, :, 5] - coordinates[:, :, 6]).norm(dim=-1)
    hip_width = (coordinates[:, :, 11] - coordinates[:, :, 12]).norm(dim=-1)
    shoulder_pair = valid[:, :, 5] & valid[:, :, 6]
    hip_pair = valid[:, :, 11] & valid[:, :, 12]
    shoulder_coverage = shoulder_pair.sum(dim=1)
    hip_coverage = hip_pair.sum(dim=1)
    use_shoulder_scale = (shoulder_coverage > 0) & (2 * shoulder_coverage >= hip_coverage)
    canonical_width = torch.where(use_shoulder_scale[:, None], shoulder_width, hip_width)
    canonical_width_valid = torch.where(use_shoulder_scale[:, None], shoulder_pair, hip_pair)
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
        numerator = F.avg_pool1d(flattened, smooth_frames, stride=1, padding=smooth_frames // 2)
        denominator = F.avg_pool1d(counts, smooth_frames, stride=1, padding=smooth_frames // 2)
        result = numerator / denominator.clamp_min(1 / smooth_frames)
        return result.reshape(batch_size, nodes, channels, steps).permute(0, 3, 1, 2)

    normalized = smooth(normalized, valid)
    root_frame_valid = all_valid & root_supported & reliable_reference[:, None]
    root_normalized = smooth(root_normalized[:, :, None], root_frame_valid[:, :, None])[:, :, 0]

    velocity = torch.zeros_like(normalized)
    velocity[:, 1:] = (normalized[:, 1:] - normalized[:, :-1]) * fps
    velocity_valid = torch.zeros_like(valid)
    velocity_valid[:, 1:] = valid[:, 1:] & valid[:, :-1]
    joint_speed = torch.where(velocity_valid, velocity.norm(dim=-1), 0)

    batch, source_steps = pose3d.shape[:2]
    boundary_index = boundary_index.reshape(-1).to(device=pose3d.device, dtype=pose3d.dtype)
    if boundary_index.shape[0] != batch:
        raise ValueError("boundary_index must contain one value per sample")
    if (
        not torch.isfinite(boundary_index).all()
        or ((boundary_index < 1) | (boundary_index > source_steps - 1)).any()
    ):
        raise ValueError("boundary_index is outside the teacher timeline")
    boundary_frames = boundary_index.round().long()
    search_start_index = search_start_index.reshape(-1).to(device=pose3d.device, dtype=pose3d.dtype)
    if search_start_index.shape[0] != batch:
        raise ValueError("search_start_index must contain one value per sample")
    if (
        not torch.isfinite(search_start_index).all()
        or ((search_start_index < 1) | (search_start_index > source_steps - 1)).any()
    ):
        raise ValueError("search_start_index is outside the teacher timeline")
    search_start_frames = search_start_index.round().long()
    if (search_start_frames > boundary_frames).any():
        raise ValueError("search_start_index must not be after boundary_index")

    # Keep each part's joint set fixed at the start of onset search. Otherwise a
    # joint disappearing mid-window changes the mean itself and creates a fake event.
    sample_ids = torch.arange(batch, device=pose3d.device)
    search_joint_valid = velocity_valid[sample_ids, search_start_frames]
    fixed_membership = membership.bool()[None] & search_joint_valid[:, None]
    weights = fixed_membership[:, None].to(dtype=pose3d.dtype)
    denominator = weights.sum(dim=-1)
    part_speed = torch.einsum("btpv,btv->btp", weights, joint_speed)
    part_speed = part_speed / denominator.clamp_min(1)
    part_valid = (~fixed_membership[:, None] | velocity_valid[:, :, None]).all(
        dim=-1
    ) & fixed_membership.any(dim=-1)[:, None]

    root_velocity = torch.zeros_like(root_normalized)
    root_velocity[:, 1:] = (root_normalized[:, 1:] - root_normalized[:, :-1]) * fps
    root_velocity_valid = torch.zeros_like(root_frame_valid)
    root_velocity_valid[:, 1:] = root_frame_valid[:, 1:] & root_frame_valid[:, :-1]
    root_speed = torch.where(root_velocity_valid, root_velocity.norm(dim=-1), 0)
    motion_speed = torch.cat((part_speed, root_speed[..., None]), dim=-1)
    motion_valid = torch.cat((part_valid, root_velocity_valid[..., None]), dim=-1)

    # Right-censor on the raw teacher timeline. A later valid frame must never
    # resurrect supervision after the first unrecoverable tracking gap.
    for sample in range(batch):
        search_start = int(search_start_frames[sample].item())
        continuous = motion_valid[sample, search_start:].long().cumprod(dim=0).bool()
        motion_valid[sample, search_start:] &= continuous

    source_bins = _search_relative_bins(
        source_steps,
        search_start_frames,
        num_steps,
        device=pose3d.device,
        dtype=pose3d.dtype,
    )
    valid_counts = torch.zeros(
        batch,
        num_steps,
        motion_valid.shape[-1],
        device=pose3d.device,
        dtype=torch.long,
    )
    source_ids = torch.arange(source_steps, device=pose3d.device)[None]
    searchable_frames = source_ids >= search_start_frames[:, None]
    searchable_motion_valid = motion_valid & searchable_frames[:, :, None]
    valid_counts.scatter_add_(
        1,
        source_bins[:, :, None].expand_as(motion_valid),
        searchable_motion_valid.long(),
    )
    total_counts = torch.zeros_like(valid_counts)
    total_counts.scatter_add_(
        1,
        source_bins[:, :, None].expand_as(motion_valid),
        searchable_frames[:, :, None].expand_as(motion_valid).long(),
    )
    # Requiring every source frame assigned to a bin prevents an invalid frame
    # from being hidden by a valid neighbour that rounds into the same bin.
    time_valid = (total_counts > 0) & (valid_counts == total_counts)
    search_start_bins = torch.zeros(batch, device=pose3d.device, dtype=torch.long)

    onset_bins = torch.zeros(batch, membership.shape[0] + 1, device=pose3d.device, dtype=torch.long)
    event_observed = torch.zeros_like(onset_bins, dtype=torch.bool)
    supervision_valid = torch.zeros_like(onset_bins, dtype=torch.bool)
    sustained_frames = max(2, math.ceil(min_duration_seconds * fps))
    minimum_baseline = max(4, math.ceil(0.15 * fps), sustained_frames + 1)
    for sample in range(batch):
        search_start = int(search_start_frames[sample].item())
        for part in range(membership.shape[0] + 1):
            baseline_valid = torch.where(motion_valid[sample, :search_start, part])[0]
            searchable = torch.where(motion_valid[sample, search_start:, part])[0]
            start_bin = int(search_start_bins[sample].item())
            if (
                baseline_valid.numel() < minimum_baseline
                or not searchable.numel()
                or not time_valid[sample, start_bin:, part].any()
            ):
                continue
            supervision_valid[sample, part] = True
            baseline = motion_speed[sample, baseline_valid, part]
            median = torch.quantile(baseline, 0.5)
            mad = torch.quantile((baseline - median).abs(), 0.5)
            threshold = torch.maximum(
                median + threshold_z * 1.4826 * mad,
                torch.as_tensor(min_motion_speed, device=pose3d.device),
            )
            active = (motion_speed[sample, :, part] > threshold) & motion_valid[sample, :, part]
            if active.numel() < sustained_frames:
                continue
            sustained = active.unfold(0, sustained_frames, 1).all(dim=-1)
            candidate_time = torch.arange(sustained.shape[0], device=pose3d.device)
            candidates = torch.where(sustained & (candidate_time >= search_start))[0]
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
        semantic_weight: float = 1.0,
        semantic_temperature: float = 0.07,
        semantic_teacher_temperature: float = 0.2,
        semantic_coverage_weight: float = 0.1,
        minimum_temporal_entropy_fraction: float = 0.5,
        minimum_scale_entropy_fraction: float = 0.5,
        semantic_multiscale_weight: float = 0.05,
        skeleton_weight: float = 0.3,
        future_branch_weight: float = 0.5,
        grounding_weight: float = 0.0,
        grounding_mode_weight: float = 0.1,
        grounding_margin: float = 0.1,
        view_weight: float = 0.2,
        transition_weight: float = 0.1,
        trajectory_weight: float = 0.2,
        order_weight: float = 0.05,
        hierarchy_weight: float = 0.05,
        smoothness_weight: float = 0.02,
        onset_threshold_z: float = 3.0,
        teacher_fps: float = 30.0,
        onset_min_speed: float = 0.05,
        onset_min_duration: float = 0.1,
        max_joint_gap_seconds: float = 0.1,
        max_root_gap_seconds: float = 0.2,
        hand_select_weight: float = 0.1,
        hand_wrist_weight: float = 0.2,
        hand_semantic_weight: float = 0.2,
        hand_teacher_temperature: float = 0.2,
        distributed_backward: bool = True,
        parts: tuple[PartDefinition, ...] | None = None,
    ) -> None:
        super().__init__()
        loss_weights = (
            semantic_weight,
            semantic_coverage_weight,
            semantic_multiscale_weight,
            skeleton_weight,
            future_branch_weight,
            grounding_weight,
            grounding_mode_weight,
            view_weight,
            transition_weight,
            trajectory_weight,
            order_weight,
            hierarchy_weight,
            smoothness_weight,
            hand_select_weight,
            hand_wrist_weight,
            hand_semantic_weight,
        )
        if not all(math.isfinite(weight) and weight >= 0 for weight in loss_weights):
            raise ValueError("loss weights must be finite and non-negative")
        semantic_temperatures = (semantic_temperature, semantic_teacher_temperature)
        if not all(math.isfinite(value) and value > 0 for value in semantic_temperatures):
            raise ValueError("semantic temperatures must be positive")
        if not math.isfinite(hand_teacher_temperature) or hand_teacher_temperature <= 0:
            raise ValueError("hand_teacher_temperature must be positive")
        entropy_fractions = (
            minimum_temporal_entropy_fraction,
            minimum_scale_entropy_fraction,
        )
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in entropy_fractions):
            raise ValueError("minimum semantic entropy fractions must be in [0, 1]")
        if not math.isfinite(grounding_margin) or grounding_margin < 0:
            raise ValueError("grounding_margin must be finite and non-negative")
        teacher_options = (
            onset_threshold_z,
            teacher_fps,
            onset_min_speed,
            onset_min_duration,
            max_joint_gap_seconds,
            max_root_gap_seconds,
        )
        if not all(math.isfinite(value) for value in teacher_options):
            raise ValueError("teacher timing and motion thresholds must be finite")
        if onset_threshold_z <= 0 or teacher_fps <= 0:
            raise ValueError("onset_threshold_z and teacher_fps must be positive")
        if (
            onset_min_speed < 0
            or onset_min_duration <= 0
            or max_joint_gap_seconds < 0
            or max_root_gap_seconds < 0
        ):
            raise ValueError("teacher motion threshold and duration are invalid")
        self.semantic_weight = semantic_weight
        self.semantic_temperature = semantic_temperature
        self.semantic_teacher_temperature = semantic_teacher_temperature
        self.semantic_coverage_weight = semantic_coverage_weight
        self.minimum_temporal_entropy_fraction = minimum_temporal_entropy_fraction
        self.minimum_scale_entropy_fraction = minimum_scale_entropy_fraction
        self.semantic_multiscale_weight = semantic_multiscale_weight
        self.skeleton_weight = skeleton_weight
        self.future_branch_weight = future_branch_weight
        self.grounding_weight = grounding_weight
        self.grounding_mode_weight = grounding_mode_weight
        self.grounding_margin = grounding_margin
        self.view_weight = view_weight
        self.transition_weight = transition_weight
        self.trajectory_weight = trajectory_weight
        self.order_weight = order_weight
        self.hierarchy_weight = hierarchy_weight
        self.smoothness_weight = smoothness_weight
        self.onset_threshold_z = onset_threshold_z
        self.teacher_fps = teacher_fps
        self.onset_min_speed = onset_min_speed
        self.onset_min_duration = onset_min_duration
        self.max_joint_gap_seconds = max_joint_gap_seconds
        self.max_root_gap_seconds = max_root_gap_seconds
        self.hand_select_weight = hand_select_weight
        self.hand_wrist_weight = hand_wrist_weight
        self.hand_semantic_weight = hand_semantic_weight
        self.hand_teacher_temperature = hand_teacher_temperature
        self.distributed_backward = distributed_backward
        selected_parts = parts or coco17_parts()
        self.register_buffer(
            "membership",
            part_membership_matrix(selected_parts, 17),
            persistent=False,
        )
        self.register_buffer(
            "hierarchy_edges",
            torch.tensor(anatomical_edges(selected_parts, include_root=True), dtype=torch.long),
            persistent=False,
        )

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: torch.Tensor,
        *,
        future_pose3d: torch.Tensor | None = None,
        future_pose3d_valid: torch.Tensor | None = None,
        future_pose3d_boundary_index: torch.Tensor | None = None,
        future_pose3d_search_start_index: torch.Tensor | None = None,
        future_pose2d: torch.Tensor | None = None,
        future_pose2d_valid: torch.Tensor | None = None,
        future_pose2d_search_start_index: torch.Tensor | None = None,
        interaction_object_mask: torch.Tensor | None = None,
        interaction_object_valid: torch.Tensor | None = None,
        interaction_object_confidence: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if outputs["logits"].ndim == 3:
            batch, horizons = outputs["logits"].shape[:2]
            if horizons != 4 or targets.shape != (batch,):
                raise ValueError("annotation loss requires logits [B,4,C] and targets [B]")
            flat_outputs = {
                name: value.flatten(0, 1)
                if isinstance(value, torch.Tensor)
                and value.ndim >= 2
                and value.shape[:2] == (batch, horizons)
                else value
                for name, value in outputs.items()
            }

            def flatten_teacher(value: torch.Tensor | None) -> torch.Tensor | None:
                if value is None:
                    return None
                if value.ndim >= 2 and value.shape[:2] == (batch, horizons):
                    return value.flatten(0, 1)
                return value

            result = self.forward(
                flat_outputs,
                targets[:, None].expand(-1, horizons).reshape(-1),
                future_pose3d=flatten_teacher(future_pose3d),
                future_pose3d_valid=flatten_teacher(future_pose3d_valid),
                future_pose3d_boundary_index=flatten_teacher(future_pose3d_boundary_index),
                future_pose3d_search_start_index=flatten_teacher(future_pose3d_search_start_index),
                future_pose2d=flatten_teacher(future_pose2d),
                future_pose2d_valid=flatten_teacher(future_pose2d_valid),
                future_pose2d_search_start_index=flatten_teacher(future_pose2d_search_start_index),
                interaction_object_mask=flatten_teacher(interaction_object_mask),
                interaction_object_valid=flatten_teacher(interaction_object_valid),
                interaction_object_confidence=flatten_teacher(interaction_object_confidence),
            )
            if "hand_selection_logits" in outputs:
                selected = outputs["hand_selection_logits"].argmax(dim=-1)
                result["hand_argmax_agreement"] = (
                    selected == selected[:, :1]
                ).all(dim=1).float().mean().detach()
            return result
        raw_statistics: dict[str, torch.Tensor] = {}

        def masked_mean(name: str, local_sum: torch.Tensor, local_count: torch.Tensor) -> torch.Tensor:
            raw_statistics[f"{name}_sum"] = local_sum.detach()
            raw_statistics[f"{name}_count"] = local_count.detach().to(local_sum.dtype)
            return distributed_masked_mean_for_backward(
                local_sum,
                local_count,
                enabled=self.distributed_backward,
            )

        semantic_per_sample = F.cross_entropy(
            outputs["logits"] / self.semantic_temperature, targets, reduction="none"
        )
        semantic = masked_mean(
            "semantic",
            semantic_per_sample.sum(),
            torch.as_tensor(semantic_per_sample.numel(), device=semantic_per_sample.device),
        )
        skeleton_per_sample = F.cross_entropy(
            outputs["skeleton_logits"] / self.semantic_temperature,
            targets,
            reduction="none",
        )
        skeleton = masked_mean(
            "skeleton",
            skeleton_per_sample.sum(),
            torch.as_tensor(skeleton_per_sample.numel(), device=skeleton_per_sample.device),
        )
        future_branch = outputs["logits"].sum() * 0
        if self.future_branch_weight:
            if "routed_logits" not in outputs:
                raise ValueError("routed_logits are required when future_branch_weight is non-zero")
            future_branch_per_sample = F.cross_entropy(
                outputs["routed_logits"] / self.semantic_temperature,
                targets,
                reduction="none",
            )
            future_branch = masked_mean(
                "future_branch",
                future_branch_per_sample.sum(),
                torch.as_tensor(
                    future_branch_per_sample.numel(), device=future_branch_per_sample.device
                ),
            )

        semantic_multiscale = outputs["logits"].sum() * 0
        semantic_contrast = semantic_multiscale
        semantic_temporal_coverage = semantic_multiscale
        semantic_scale_coverage = semantic_multiscale
        if self.semantic_multiscale_weight:
            required = (
                "semantic_query",
                "scale_semantics",
                "scale_valid",
                "token_attention_logits",
                "token_valid",
                "token_scale_ids",
                "token_time_centers",
                "class_text_embeddings",
            )
            if any(name not in outputs for name in required):
                raise ValueError("multi-scale semantic outputs are required for semantic loss")
            semantic_query = outputs["semantic_query"]
            scale_semantics = outputs["scale_semantics"]
            scale_valid = outputs["scale_valid"]
            token_attention_logits = outputs["token_attention_logits"]
            token_valid = outputs["token_valid"]
            token_scale_ids = outputs["token_scale_ids"]
            token_time_centers = outputs["token_time_centers"]
            if semantic_query.shape != (scale_semantics.shape[0], scale_semantics.shape[2]):
                raise ValueError("semantic query and scale embeddings must share [B, E]")
            if scale_valid.shape != scale_semantics.shape[:2] or scale_valid.dtype != torch.bool:
                raise ValueError("semantic scale validity must be boolean and match scale views")
            if (
                token_attention_logits.shape != token_valid.shape
                or token_valid.dtype != torch.bool
                or token_scale_ids.shape != (token_valid.shape[1],)
                or token_scale_ids.dtype != torch.long
                or token_time_centers.shape != token_scale_ids.shape
                or not token_time_centers.is_floating_point()
                or not torch.isfinite(token_time_centers).all()
            ):
                raise ValueError("semantic token attention, validity, scale, and time do not match")
            if token_attention_logits.shape[0] != scale_semantics.shape[0]:
                raise ValueError("semantic token and scale batch sizes do not match")
            if not token_valid.any(dim=-1).all():
                raise ValueError("every sample needs at least one valid semantic token")
            if (token_scale_ids < 0).any() or (token_scale_ids >= scale_semantics.shape[1]).any():
                raise ValueError("semantic token scale ids are out of range")
            prototypes = outputs["class_text_embeddings"]
            target_prototypes = prototypes.index_select(0, targets)
            semantic_targets = (
                target_prototypes @ prototypes.transpose(0, 1) / self.semantic_teacher_temperature
            ).softmax(dim=-1)
            token_log_attention = F.log_softmax(
                token_attention_logits.masked_fill(~token_valid, -torch.inf), dim=-1
            )

            scale_log_mass = []
            for scale_index in range(scale_semantics.shape[1]):
                scale_mask = token_valid & (token_scale_ids[None] == scale_index)
                scale_log_mass.append(
                    torch.logsumexp(
                        token_log_attention.masked_fill(~scale_mask, -torch.inf), dim=-1
                    )
                )
            scale_log_mass = torch.stack(scale_log_mass, dim=-1)
            safe_scale_log_mass = torch.where(
                scale_valid, scale_log_mass, torch.zeros_like(scale_log_mass)
            )
            scale_mass = torch.where(
                scale_valid, scale_log_mass.exp(), torch.zeros_like(scale_log_mass)
            )
            scale_entropy = -(scale_mass * safe_scale_log_mass).sum(dim=-1)
            maximum_scale_entropy = scale_valid.sum(dim=-1).to(scale_entropy.dtype).log()
            semantic_scale_coverage = F.relu(
                self.minimum_scale_entropy_fraction * maximum_scale_entropy - scale_entropy
            ).mean()

            num_time_bins = scale_semantics.shape[1]
            token_age = (-token_time_centers).clamp_min(0)
            oldest_age = token_age.max().clamp_min(torch.finfo(token_age.dtype).eps)
            token_time_ids = ((token_age / oldest_age) * num_time_bins).floor().long()
            token_time_ids = token_time_ids.clamp_max(num_time_bins - 1)
            time_log_mass = []
            time_valid = []
            for time_index in range(num_time_bins):
                time_mask = token_valid & (token_time_ids[None] == time_index)
                time_valid.append(time_mask.any(dim=-1))
                time_log_mass.append(
                    torch.logsumexp(token_log_attention.masked_fill(~time_mask, -torch.inf), dim=-1)
                )
            time_valid = torch.stack(time_valid, dim=-1)
            time_log_mass = torch.stack(time_log_mass, dim=-1)
            safe_time_log_mass = torch.where(
                time_valid, time_log_mass, torch.zeros_like(time_log_mass)
            )
            time_mass = torch.where(
                time_valid, time_log_mass.exp(), torch.zeros_like(time_log_mass)
            )
            time_entropy = -(time_mass * safe_time_log_mass).sum(dim=-1)
            maximum_time_entropy = time_valid.sum(dim=-1).to(time_entropy.dtype).log()
            semantic_temporal_coverage = F.relu(
                self.minimum_temporal_entropy_fraction * maximum_time_entropy - time_entropy
            ).mean()

            query_log_probs = (
                semantic_query @ prototypes.transpose(0, 1) / self.semantic_temperature
            ).log_softmax(dim=-1)
            query_contrast = -(semantic_targets.detach() * query_log_probs).sum(dim=-1).mean()
            scale_log_probs = (
                scale_semantics @ prototypes.transpose(0, 1) / self.semantic_temperature
            ).log_softmax(dim=-1)
            scale_contrast = -torch.einsum("bc,bsc->bs", semantic_targets.detach(), scale_log_probs)
            scale_contrast = (scale_contrast * scale_mass.detach()).sum(dim=-1).mean()
            semantic_contrast = 0.5 * (query_contrast + scale_contrast)
            semantic_multiscale = semantic_contrast + self.semantic_coverage_weight * (
                semantic_temporal_coverage + semantic_scale_coverage
            )

        grounding = outputs["logits"].sum() * 0
        grounding_mass = grounding
        grounding_mode = grounding
        grounding_valid_count = grounding.detach()
        grounding_valid_frame_fraction = grounding.detach()
        attention_mass_inside_object = grounding.detach()
        router_peak_inside_object_fraction = grounding.detach()
        router_center_inside_object_fraction = grounding.detach()
        router_center_to_object_center_distance = grounding.detach()
        if self.grounding_weight:
            if interaction_object_mask is None:
                raise ValueError(
                    "interaction_object_mask is required when grounding_weight is non-zero"
                )
            if "object_logits" not in outputs or "object_grid_size" not in outputs:
                raise ValueError("object logits and their two-dimensional grid are required")
            object_logits = outputs["object_logits"]
            object_grid_size = outputs["object_grid_size"]
            if (
                object_grid_size.shape != (2,)
                or object_grid_size.dtype != torch.long
                or (object_grid_size < 1).any()
            ):
                raise ValueError("object_grid_size must contain two positive dimensions")
            expected_mask_shape = (
                *object_logits.shape[:2],
                *object_grid_size.tolist(),
            )
            if interaction_object_mask.shape != expected_mask_shape:
                raise ValueError("interaction_object_mask must match object logits and exact grid")
            object_mask = interaction_object_mask.to(
                device=object_logits.device, dtype=object_logits.dtype
            ).flatten(2)
            if (
                not torch.isfinite(object_mask).all()
                or ((object_mask < 0) | (object_mask > 1)).any()
            ):
                raise ValueError("interaction_object_mask must contain finite values in [0, 1]")
            if interaction_object_valid is None:
                object_valid = torch.ones(
                    object_logits.shape[:2], device=object_logits.device, dtype=torch.bool
                )
            else:
                if (
                    interaction_object_valid.shape != object_logits.shape[:2]
                    or interaction_object_valid.dtype != torch.bool
                ):
                    raise ValueError(
                        "interaction_object_valid must be boolean with shape [B, scout_frames]"
                    )
                object_valid = interaction_object_valid.to(device=object_logits.device)
            if interaction_object_confidence is None:
                object_confidence = object_valid.to(object_logits.dtype)
            else:
                if (
                    interaction_object_confidence.shape != object_logits.shape[:2]
                    or not interaction_object_confidence.is_floating_point()
                ):
                    raise ValueError(
                        "interaction_object_confidence must be floating point with shape "
                        "[B, scout_frames]"
                    )
                object_confidence = interaction_object_confidence.to(
                    device=object_logits.device, dtype=object_logits.dtype
                )
                if (
                    not torch.isfinite(object_confidence).all()
                    or ((object_confidence < 0) | (object_confidence > 1)).any()
                    or (object_valid & (object_confidence <= 0)).any()
                    or (~object_valid & (object_confidence != 0)).any()
                ):
                    raise ValueError(
                        "interaction_object_confidence must be in [0, 1], positive exactly "
                        "on valid frames"
                    )
            positive = object_mask > 0
            if (object_valid & ~positive.any(dim=-1)).any():
                raise ValueError("every valid routed frame needs an interaction-object patch")
            grounding_valid_count = object_valid.sum().to(object_logits.dtype).detach()
            grounding_valid_frame_fraction = object_valid.float().mean().detach()
            raw_statistics["grounding_valid_frame_fraction_sum"] = (
                object_valid.sum().detach().to(object_logits.dtype)
            )
            raw_statistics["grounding_valid_frame_fraction_count"] = object_logits.new_tensor(
                object_valid.numel()
            )
            grounding_mass_sum = object_logits.sum() * 0
            grounding_mode_sum = object_logits.sum() * 0
            grounding_count = object_valid.sum()
            if object_valid.any():
                valid_logits = object_logits[object_valid]
                valid_mask = object_mask[object_valid]
                valid_positive = positive[object_valid]
                valid_confidence = object_confidence[object_valid]
                relative_mask = valid_mask / valid_confidence[:, None].clamp_min(1e-8)
                relative_mask = relative_mask.clamp(max=1)
                log_mask = relative_mask.masked_fill(~valid_positive, 1).log()
                positive_logits = (valid_logits + log_mask).masked_fill(~valid_positive, -torch.inf)
                grounding_mass_per_frame = torch.logsumexp(valid_logits, dim=-1) - torch.logsumexp(
                    positive_logits, dim=-1
                )
                grounding_mass_sum = (grounding_mass_per_frame * valid_confidence).sum()
                weighted_inside_logits = (valid_logits + log_mask).masked_fill(
                    ~valid_positive, -torch.inf
                )
                max_inside = weighted_inside_logits.amax(dim=-1)
                max_outside = valid_logits.masked_fill(valid_positive, -torch.inf).amax(dim=-1)
                grounding_mode_per_frame = F.relu(max_outside - max_inside + self.grounding_margin)
                grounding_mode_sum = (grounding_mode_per_frame * valid_confidence).sum()
                attention = object_logits.softmax(dim=-1)[object_valid]
                attention_mass_per_frame = (
                    attention * valid_positive.to(attention.dtype)
                ).sum(dim=-1)
                attention_mass_inside_object = attention_mass_per_frame.mean().detach()
                raw_statistics["attention_mass_inside_object_sum"] = (
                    attention_mass_per_frame.sum().detach()
                )
                raw_statistics["attention_mass_inside_object_count"] = grounding_count.detach().to(
                    object_logits.dtype
                )
                peaks = attention.argmax(dim=-1)
                peak_inside = valid_positive.gather(1, peaks[:, None]).float()[:, 0]
                router_peak_inside_object_fraction = peak_inside.mean().detach()
                raw_statistics["router_peak_inside_object_fraction_sum"] = (
                    peak_inside.sum().detach()
                )
                raw_statistics["router_peak_inside_object_fraction_count"] = (
                    grounding_count.detach().to(object_logits.dtype)
                )
                height, width = object_grid_size.tolist()
                centers = outputs["object_centers"][object_valid]
                center_x = ((centers[:, 0] + 1) * width / 2).floor().long().clamp(0, width - 1)
                center_y = ((centers[:, 1] + 1) * height / 2).floor().long().clamp(0, height - 1)
                center_ids = center_y * width + center_x
                center_inside = valid_positive.gather(1, center_ids[:, None]).float()[:, 0]
                router_center_inside_object_fraction = center_inside.mean().detach()
                raw_statistics["router_center_inside_object_fraction_sum"] = (
                    center_inside.sum().detach()
                )
                raw_statistics["router_center_inside_object_fraction_count"] = (
                    grounding_count.detach().to(object_logits.dtype)
                )
                ys = torch.linspace(
                    -1 + 1 / height,
                    1 - 1 / height,
                    height,
                    device=object_logits.device,
                    dtype=object_logits.dtype,
                )
                xs = torch.linspace(
                    -1 + 1 / width,
                    1 - 1 / width,
                    width,
                    device=object_logits.device,
                    dtype=object_logits.dtype,
                )
                grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
                coordinates = torch.stack((grid_x, grid_y), dim=-1).flatten(0, 1)
                target_mass = valid_mask / valid_mask.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                target_centers = target_mass @ coordinates
                center_distance = (centers - target_centers).norm(dim=-1)
                router_center_to_object_center_distance = center_distance.mean().detach()
                raw_statistics["router_center_to_object_center_distance_sum"] = (
                    center_distance.sum().detach()
                )
                raw_statistics["router_center_to_object_center_distance_count"] = (
                    grounding_count.detach().to(object_logits.dtype)
                )
            grounding_mass = masked_mean(
                "grounding_mass", grounding_mass_sum, grounding_count
            )
            grounding_mode = masked_mean(
                "grounding_mode", grounding_mode_sum, grounding_count
            )
            grounding = grounding_mass + self.grounding_mode_weight * grounding_mode
            raw_statistics["grounding_sum"] = (
                grounding_mass_sum + self.grounding_mode_weight * grounding_mode_sum
            ).detach()
            raw_statistics["grounding_count"] = grounding_count.detach().to(object_logits.dtype)
        trajectory = outputs["future_pose2d"].sum() * 0
        target_pose2d = target_pose2d_valid = None
        if future_pose2d is not None:
            if future_pose2d_search_start_index is None:
                raise ValueError("future_pose2d_search_start_index is required with future_pose2d")
            target_pose2d, target_pose2d_valid = _future_2d_pose_target(
                future_pose2d,
                future_pose2d_valid,
                num_steps=outputs["future_pose2d"].shape[1],
                search_start_index=future_pose2d_search_start_index,
            )
            target_pose2d = target_pose2d.to(
                device=outputs["future_pose2d"].device,
                dtype=outputs["future_pose2d"].dtype,
            )
            target_pose2d_valid = target_pose2d_valid.to(device=outputs["future_pose2d"].device)
            trajectory_error = F.smooth_l1_loss(
                outputs["future_pose2d"], target_pose2d, reduction="none"
            ).sum(dim=-1)
            trajectory = masked_mean(
                "trajectory",
                (trajectory_error * target_pose2d_valid).sum(),
                target_pose2d_valid.sum(),
            )

        hand_select = outputs["logits"].sum() * 0
        hand_wrist = hand_select
        hand_semantic = hand_select
        coarse_wrist_error = hand_select.detach()
        refined_wrist_error = hand_select.detach()
        wrist_refinement_gain = hand_select.detach()
        hand_teacher_coverage = hand_select.detach()
        mean_hand_route_support_fraction = hand_select.detach()
        hand_route_zero_support_fraction = hand_select.detach()
        if "hand_selection_logits" in outputs:
            if future_pose2d is not None and future_pose2d_valid is not None:
                hand_teacher, sample_teacher_valid = active_hand_teacher(
                    future_pose2d,
                    future_pose2d_valid,
                    future_pose2d_search_start_index,
                    temperature=self.hand_teacher_temperature,
                )
                hand_teacher = hand_teacher.to(outputs["logits"].device)
                sample_teacher_valid = sample_teacher_valid.to(outputs["logits"].device)
                hand_teacher_coverage = sample_teacher_valid.float().mean().detach()
                raw_statistics["hand_teacher_coverage_sum"] = (
                    sample_teacher_valid.sum().detach().to(outputs["logits"].dtype)
                )
                raw_statistics["hand_teacher_coverage_count"] = outputs["logits"].new_tensor(
                    sample_teacher_valid.numel()
                )
                select_per_sample = F.kl_div(
                    F.log_softmax(outputs["hand_selection_logits"], dim=-1),
                    hand_teacher,
                    reduction="none",
                ).sum(dim=-1)
                hand_select = masked_mean(
                    "hand_select",
                    (select_per_sample * sample_teacher_valid).sum(),
                    sample_teacher_valid.sum(),
                )

                if target_pose2d is not None and target_pose2d_valid is not None:
                    student_hand = outputs["hand_selection_st"].detach().argmax(dim=-1)
                    wrist_targets = torch.stack(
                        (target_pose2d[:, :, 9], target_pose2d[:, :, 10]), dim=1
                    )
                    wrist_valid = torch.stack(
                        (target_pose2d_valid[:, :, 9], target_pose2d_valid[:, :, 10]), dim=1
                    )
                    gather_index = student_hand[:, None, None, None].expand(
                        -1, 1, wrist_targets.shape[2], 2
                    )
                    selected_target = wrist_targets.gather(1, gather_index)[:, 0]
                    selected_valid = wrist_valid.gather(
                        1, student_hand[:, None, None].expand(-1, 1, wrist_valid.shape[2])
                    )[:, 0]
                    support = outputs["hand_route_support_fraction"].detach()
                    refined_error = F.smooth_l1_loss(
                        outputs["refined_active_wrist_path"], selected_target, reduction="none"
                    ).sum(dim=-1)
                    weighted_valid = selected_valid.to(refined_error.dtype) * support[:, None]
                    coarse_error = (outputs["coarse_selected_wrist_path"] - selected_target).norm(
                        dim=-1
                    )
                    refined_distance = (
                        outputs["refined_active_wrist_path"] - selected_target
                    ).norm(dim=-1)
                    denominator = weighted_valid.sum()
                    hand_wrist = masked_mean(
                        "hand_wrist", (refined_error * weighted_valid).sum(), denominator
                    )
                    safe_denominator = denominator.clamp_min(1)
                    coarse_wrist_error = (
                        (coarse_error * weighted_valid).sum() / safe_denominator
                    )
                    refined_wrist_error = (
                        (refined_distance * weighted_valid).sum() / safe_denominator
                    )
                    wrist_refinement_gain = coarse_wrist_error - refined_wrist_error
                    for name, values in (
                        ("coarse_wrist_error", coarse_error),
                        ("refined_wrist_error", refined_distance),
                        ("wrist_refinement_gain", coarse_error - refined_distance),
                    ):
                        raw_statistics[f"{name}_sum"] = (
                            values.mul(weighted_valid).sum().detach()
                        )
                        raw_statistics[f"{name}_count"] = denominator.detach()
            route_support = outputs["hand_route_support_fraction"].detach()
            route_valid = route_support > 0
            mean_hand_route_support_fraction = route_support.mean()
            hand_route_zero_support_fraction = (~route_valid).float().mean()
            raw_statistics["mean_hand_route_support_fraction_sum"] = route_support.sum()
            raw_statistics["mean_hand_route_support_fraction_count"] = route_support.new_tensor(
                route_support.numel()
            )
            raw_statistics["hand_route_zero_support_fraction_sum"] = (
                (~route_valid).sum().to(route_support.dtype)
            )
            raw_statistics["hand_route_zero_support_fraction_count"] = route_support.new_tensor(
                route_support.numel()
            )
            semantic_per_sample = F.cross_entropy(
                outputs["hand_semantic_logits"] / self.semantic_temperature,
                targets,
                reduction="none",
            )
            hand_semantic = masked_mean(
                "hand_semantic",
                (semantic_per_sample * route_support).sum(),
                route_support.sum(),
            )
        view = outputs["predicted_view"].sum() * 0
        if "teacher_view" in outputs:
            view_per_sample = 1 - F.cosine_similarity(
                outputs["predicted_view"], outputs["teacher_view"], dim=-1
            )
            teacher_view_valid = outputs.get(
                "teacher_view_valid", torch.ones_like(view_per_sample, dtype=torch.bool)
            ).to(device=view_per_sample.device, dtype=torch.bool)
            view = masked_mean(
                "view",
                (view_per_sample * teacher_view_valid).sum(),
                teacher_view_valid.sum(),
            )

        body_centers = outputs["past_body_centers"]
        body_valid = outputs["past_body_route_valid"]
        body_smooth_sum, body_smooth_count = canonical_curve_statistics(
            body_centers, body_valid
        )
        body_smooth = masked_mean(
            "body_smooth",
            body_smooth_sum,
            body_smooth_count,
        )
        object_centers = outputs["object_centers"]
        object_smooth_sum, object_smooth_count = canonical_curve_statistics(object_centers)
        object_smooth = masked_mean(
            "object_smooth", object_smooth_sum, object_smooth_count
        )
        future_pose = outputs["future_pose2d"]
        future_smooth_sum, future_smooth_count = canonical_curve_statistics(future_pose)
        future_smooth = masked_mean(
            "future_smooth", future_smooth_sum, future_smooth_count
        )
        smoothness = body_smooth + object_smooth + future_smooth

        hazard_logits = outputs["future_hazard_logits"]
        zero = hazard_logits.sum() * 0
        transition = zero
        order = zero
        hierarchy = zero
        if future_pose3d is not None:
            with torch.no_grad():
                onset_bins, event_observed, time_valid, supervision_valid = future_3d_onset_target(
                    future_pose3d,
                    future_pose3d_valid,
                    self.membership,
                    num_steps=hazard_logits.shape[1],
                    boundary_index=future_pose3d_boundary_index,
                    search_start_index=future_pose3d_search_start_index,
                    threshold_z=self.onset_threshold_z,
                    fps=self.teacher_fps,
                    min_motion_speed=self.onset_min_speed,
                    min_duration_seconds=self.onset_min_duration,
                    max_joint_gap_seconds=self.max_joint_gap_seconds,
                    max_root_gap_seconds=self.max_root_gap_seconds,
                )
            onset_bins = onset_bins.to(hazard_logits.device)
            event_observed = event_observed.to(hazard_logits.device)
            time_valid = time_valid.to(hazard_logits.device)
            supervision_valid = supervision_valid.to(hazard_logits.device)
            event_targets = torch.zeros_like(hazard_logits)
            event_targets.scatter_(
                1,
                onset_bins[:, None],
                event_observed[:, None].to(hazard_logits.dtype),
            )
            time_ids = torch.arange(hazard_logits.shape[1], device=hazard_logits.device)[
                None, :, None
            ]
            last_valid = (time_ids * time_valid).amax(dim=1)
            risk_end = torch.where(event_observed, onset_bins, last_valid)
            at_risk = time_valid & (time_ids <= risk_end[:, None])
            at_risk = at_risk & supervision_valid[:, None]
            survival_nll = F.binary_cross_entropy_with_logits(
                hazard_logits, event_targets, reduction="none"
            )
            transition_per_part = (survival_nll * at_risk).sum(dim=1)
            transition = masked_mean(
                "transition",
                (transition_per_part * supervision_valid).sum(),
                supervision_valid.sum(),
            )

            student_time = outputs["expected_transition_phase"]
            teacher_time = onset_bins.to(hazard_logits.dtype) / max(hazard_logits.shape[1] - 1, 1)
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
            order_error = F.smooth_l1_loss(student_order, teacher_order, reduction="none")
            order = masked_mean(
                "order", (order_error * pair_weight).sum(), pair_weight.sum()
            )

            if self.hierarchy_edges.numel():
                parent, child = self.hierarchy_edges.unbind(dim=1)
                edge_valid = event_observed[:, parent] & event_observed[:, child]
                student_delta = student_time[:, child] - student_time[:, parent]
                teacher_delta = teacher_time[:, child] - teacher_time[:, parent]
                edge_error = F.smooth_l1_loss(student_delta, teacher_delta, reduction="none")
                hierarchy = masked_mean(
                    "hierarchy", (edge_error * edge_valid).sum(), edge_valid.sum()
                )

        statistic_zero = outputs["logits"].sum().detach() * 0
        for name in (
            "grounding",
            "grounding_mass",
            "grounding_mode",
            "trajectory",
            "view",
            "transition",
            "order",
            "hierarchy",
            "hand_select",
            "hand_wrist",
            "hand_semantic",
        ):
            raw_statistics.setdefault(f"{name}_sum", statistic_zero)
            raw_statistics.setdefault(f"{name}_count", statistic_zero)
        batch_count = torch.as_tensor(
            targets.numel(), device=outputs["logits"].device, dtype=outputs["logits"].dtype
        )
        raw_statistics["final_sum"] = raw_statistics["semantic_sum"]
        raw_statistics["final_count"] = raw_statistics["semantic_count"]
        for name, value in (
            ("semantic_multiscale", semantic_multiscale),
            ("semantic_contrast", semantic_contrast),
            ("semantic_temporal_coverage", semantic_temporal_coverage),
            ("semantic_scale_coverage", semantic_scale_coverage),
            ("smoothness", smoothness),
        ):
            raw_statistics[f"{name}_sum"] = (value.detach() * batch_count).detach()
            raw_statistics[f"{name}_count"] = batch_count.detach()

        total = (
            self.semantic_weight * semantic
            + self.semantic_multiscale_weight * semantic_multiscale
            + self.skeleton_weight * skeleton
            + self.future_branch_weight * future_branch
            + self.grounding_weight * grounding
            + self.view_weight * view
            + self.transition_weight * transition
            + self.trajectory_weight * trajectory
            + self.order_weight * order
            + self.hierarchy_weight * hierarchy
            + self.smoothness_weight * smoothness
            + self.hand_select_weight * hand_select
            + self.hand_wrist_weight * hand_wrist
            + self.hand_semantic_weight * hand_semantic
        )
        return {
            "loss": total,
            "final": semantic,
            "semantic": semantic,
            "semantic_multiscale": semantic_multiscale,
            "semantic_contrast": semantic_contrast,
            "semantic_temporal_coverage": semantic_temporal_coverage,
            "semantic_scale_coverage": semantic_scale_coverage,
            "skeleton": skeleton,
            "future_branch": future_branch,
            "grounding": grounding,
            "grounding_mass": grounding_mass,
            "grounding_mode": grounding_mode,
            "grounding_valid_count": grounding_valid_count,
            "grounding_valid_frame_fraction": grounding_valid_frame_fraction,
            "attention_mass_inside_object": attention_mass_inside_object,
            "router_peak_inside_object_fraction": router_peak_inside_object_fraction,
            "router_center_inside_object_fraction": router_center_inside_object_fraction,
            "router_center_to_object_center_distance": router_center_to_object_center_distance,
            "trajectory": trajectory,
            "view": view,
            "transition": transition,
            "order": order,
            "hierarchy": hierarchy,
            "smoothness": smoothness,
            "hand_select": hand_select,
            "hand_wrist": hand_wrist,
            "hand_semantic": hand_semantic,
            "weighted_hand_select": self.hand_select_weight * hand_select,
            "weighted_hand_wrist": self.hand_wrist_weight * hand_wrist,
            "weighted_hand_semantic": self.hand_semantic_weight * hand_semantic,
            "coarse_wrist_error": coarse_wrist_error,
            "refined_wrist_error": refined_wrist_error,
            "wrist_refinement_gain": wrist_refinement_gain,
            "hand_teacher_coverage": hand_teacher_coverage,
            "mean_hand_route_support_fraction": mean_hand_route_support_fraction,
            "hand_route_zero_support_fraction": hand_route_zero_support_fraction,
            **raw_statistics,
        }
