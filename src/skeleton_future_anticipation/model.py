from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .config import SkeletonFutureConfig, TemporalSlice
from .parts import PartDefinition, anatomical_edges, coco17_parts, part_membership_matrix
from .spatial import normalized_xy_to_isotropic
from .temporal import bounded_interpolation_valid, interpolate_missing, scout_frame_indices


def _relative_frame_times(
    frame_indices: torch.Tensor,
    total_frames: int,
    fps: float,
) -> torch.Tensor:
    return (frame_indices - total_frames) / fps


class ContinuousTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim <= 0 or dim % 2:
            raise ValueError("dim must be positive and even")
        self.register_buffer("frequencies", torch.logspace(0, 2, dim // 2), persistent=False)
        self.projection = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, seconds: torch.Tensor) -> torch.Tensor:
        angles = seconds.unsqueeze(-1) * self.frequencies * math.pi
        return self.projection(torch.cat((angles.sin(), angles.cos()), dim=-1))


class DINOv2Encoder(nn.Module):
    """Adapter for an already-loaded official DINOv2 backbone."""

    def __init__(self, backbone: nn.Module, patch_size: int = 14) -> None:
        super().__init__()
        if patch_size < 1:
            raise ValueError("patch_size must be positive")
        self.backbone = backbone
        self.patch_size = patch_size
        self.register_buffer(
            "mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1), persistent=False
        )

    def forward(self, video: torch.Tensor) -> dict[str, Any]:
        if video.ndim != 5 or video.shape[2] != 3:
            raise ValueError("video must have shape [B, T, 3, H, W]")
        batch, frames, _, height, width = video.shape
        images = video.flatten(0, 1)
        features = self.backbone.forward_features((images - self.mean) / self.std)
        global_tokens = features["x_norm_clstoken"]
        patch_tokens = features["x_norm_patchtokens"]
        grid_size = (height // self.patch_size, width // self.patch_size)
        if patch_tokens.shape[1] != grid_size[0] * grid_size[1]:
            raise ValueError("DINOv2 patch count does not match input size and patch_size")
        return {
            "global": global_tokens.reshape(batch, frames, -1),
            "patches": patch_tokens.reshape(batch, frames, patch_tokens.shape[1], -1),
            "grid_size": grid_size,
        }


class X3DFeatureEncoder(nn.Module):
    """Optional adapter from a headless X3D backbone to the local-video contract."""

    def __init__(
        self,
        backbone: nn.Module,
        output_dim: int,
        *,
        feature_dim: int | None = None,
        clip_length: int | None = None,
        input_size: int | None = None,
        temporal_stride: float | None = None,
    ) -> None:
        super().__init__()
        feature_dim = output_dim if feature_dim is None else feature_dim
        if min(output_dim, feature_dim) < 1:
            raise ValueError("feature_dim and output_dim must be positive")
        if not (clip_length is None and input_size is None and temporal_stride is None) and (
            clip_length is None or input_size is None or temporal_stride is None
        ):
            raise ValueError(
                "clip_length, input_size, and temporal_stride must be configured together"
            )
        if clip_length is not None and min(clip_length, input_size) < 1:
            raise ValueError("clip_length and input_size must be positive")
        if temporal_stride is not None and (
            not math.isfinite(temporal_stride) or temporal_stride <= 0
        ):
            raise ValueError("temporal_stride must be finite and positive")
        self.backbone = backbone
        self.output_dim = output_dim
        self.feature_dim = feature_dim
        self.clip_length = clip_length
        self.input_size = input_size
        self.temporal_stride = temporal_stride
        self.output_projection = (
            nn.Identity() if feature_dim == output_dim else nn.Linear(feature_dim, output_dim)
        )
        self.register_buffer(
            "mean", torch.tensor((0.45, 0.45, 0.45)).view(1, 3, 1, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor((0.225, 0.225, 0.225)).view(1, 3, 1, 1, 1), persistent=False
        )

    @classmethod
    def from_pytorchvideo_x3d_s(
        cls,
        backbone: nn.Module,
        *,
        output_dim: int,
        input_fps: float = 30.0,
    ) -> X3DFeatureEncoder:
        """Adapt the official pretrained PyTorchVideo X3D-S classifier in place."""

        if not math.isfinite(input_fps) or input_fps <= 0:
            raise ValueError("input_fps must be finite and positive")
        blocks = getattr(backbone, "blocks", None)
        if not isinstance(blocks, nn.ModuleList) or not blocks:
            raise ValueError("official X3D-S must expose a non-empty ModuleList named blocks")
        head = blocks[-1]
        projection = getattr(head, "proj", None)
        if not isinstance(projection, nn.Linear) or getattr(head, "output_pool", None) is None:
            raise ValueError("official X3D-S head must expose Linear proj and output_pool")
        feature_dim = projection.in_features
        head.proj = nn.Identity()
        head.activation = None
        return cls(
            backbone,
            output_dim,
            feature_dim=feature_dim,
            clip_length=13,
            input_size=182,
            temporal_stride=6 * input_fps / 30,
        )

    @classmethod
    def load_pretrained_x3d_s(
        cls,
        *,
        output_dim: int,
        input_fps: float = 30.0,
        progress: bool = True,
    ) -> X3DFeatureEncoder:
        """Explicitly download and adapt the official Kinetics-pretrained X3D-S."""

        try:
            from pytorchvideo.models.hub import x3d_s
        except ImportError as error:
            raise RuntimeError(
                "Install the optional PyTorchVideo dependency before loading X3D-S"
            ) from error
        return cls.from_pytorchvideo_x3d_s(
            x3d_s(pretrained=True, progress=progress),
            output_dim=output_dim,
            input_fps=input_fps,
        )

    def forward(self, tubes: torch.Tensor) -> torch.Tensor:
        if tubes.ndim != 5 or tubes.shape[1] != 3:
            raise ValueError("tubes must have shape [B, 3, T, H, W]")
        if self.clip_length is not None:
            offsets = torch.arange(
                self.clip_length - 1,
                -1,
                -1,
                device=tubes.device,
                dtype=torch.float32,
            )
            frame_ids = (tubes.shape[2] - 1 - offsets * self.temporal_stride).round().long()
            if frame_ids[0] < 0:
                required = math.ceil((self.clip_length - 1) * self.temporal_stride) + 1
                raise ValueError(
                    f"X3D-S needs at least {required} frames at the configured input_fps"
                )
            tubes = tubes.index_select(2, frame_ids)
            tubes = F.interpolate(
                tubes,
                size=(self.clip_length, self.input_size, self.input_size),
                mode="trilinear",
                align_corners=False,
            )
        features = self.backbone((tubes - self.mean) / self.std)
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError(
                "X3D must return [B, feature_dim] before output projection, "
                f"received {tuple(features.shape)}"
            )
        return self.output_projection(features)


def freeze_batchnorm_running_stats(module: nn.Module) -> None:
    """Freeze only BatchNorm running statistics; affine parameters remain trainable."""

    for child in module.modules():
        if isinstance(child, nn.modules.batchnorm._BatchNorm):
            child.eval()


class SkeletonTransitionEncoder(nn.Module):
    """Encode causal past 2D part motion without inventing onset labels."""

    def __init__(
        self,
        config: SkeletonFutureConfig,
        parts: tuple[PartDefinition, ...] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.parts = parts or coco17_parts()
        self.num_parts = len(self.parts)
        self.register_buffer(
            "membership",
            part_membership_matrix(self.parts, config.num_joints),
            persistent=True,
        )
        dim = config.skeleton_dim
        self.joint_projection = nn.Sequential(nn.Linear(7, dim), nn.LayerNorm(dim), nn.GELU())
        self.root_projection = nn.Sequential(nn.Linear(6, dim), nn.LayerNorm(dim), nn.GELU())
        self.joint_embedding = nn.Parameter(torch.randn(config.num_joints, dim) * 0.02)
        self.part_embedding = nn.Parameter(torch.randn(self.num_parts, dim) * 0.02)
        self.root_embedding = nn.Parameter(torch.randn(dim) * 0.02)
        self.hierarchy_parent_projection = nn.Linear(dim, dim)
        self.hierarchy_child_projection = nn.Linear(dim, dim)
        self.hierarchy_parent_gate = nn.Parameter(torch.zeros(self.num_parts))
        self.hierarchy_child_gate = nn.Parameter(torch.zeros(self.num_parts))
        parent_matrix = torch.zeros(self.num_parts, self.num_parts + 1)
        child_matrix = torch.zeros(self.num_parts, self.num_parts)
        for parent, child in anatomical_edges(self.parts, include_root=True):
            parent_matrix[child, parent] = 1
            if parent < self.num_parts:
                child_matrix[parent, child] = 1
        child_matrix = child_matrix / child_matrix.sum(dim=1, keepdim=True).clamp_min(1)
        self.register_buffer("hierarchy_parent_matrix", parent_matrix, persistent=False)
        self.register_buffer("hierarchy_child_matrix", child_matrix, persistent=False)
        self.scale_embedding = nn.Parameter(torch.randn(len(config.slices), dim) * 0.02)
        self.slice_projection = nn.Sequential(nn.Linear(2 * dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.transition_projection = nn.Sequential(
            nn.Linear(3 * dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.time_embedding = ContinuousTimeEmbedding(dim)
        self.horizon_embedding = ContinuousTimeEmbedding(dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=config.num_heads,
            dim_feedforward=config.mlp_ratio * dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.order_encoder = nn.TransformerEncoder(layer, config.skeleton_layers)
        self.token_semantic_projection = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, config.semantic_dim)
        )

    @staticmethod
    def _weighted_center(
        coordinates: torch.Tensor,
        confidence: torch.Tensor,
        joints: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weights = confidence[:, :, joints]
        denominator = weights.sum(dim=2, keepdim=True)
        center = (coordinates[:, :, joints] * weights).sum(dim=2, keepdim=True)
        center = center / denominator.clamp_min(1e-4)
        return center, denominator > 1e-4

    @staticmethod
    def _smooth_masked(values: torch.Tensor, valid: torch.Tensor, window: int) -> torch.Tensor:
        if window == 1:
            return values
        weights = valid[:, None].to(values.dtype)
        numerator = F.avg_pool1d(
            (values * valid[..., None]).transpose(1, 2),
            window,
            stride=1,
            padding=window // 2,
        )
        denominator = F.avg_pool1d(weights, window, stride=1, padding=window // 2)
        return (numerator / denominator.clamp_min(1 / window)).transpose(1, 2)

    def _pose_features(
        self, pose: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        input_coordinates = pose[..., :2]
        input_confidence = pose[..., 2:3]
        confidence_finite = torch.isfinite(input_confidence)
        raw_confidence = torch.where(
            confidence_finite, input_confidence, torch.zeros_like(input_confidence)
        ).clamp(0, 1)
        joint_valid = torch.isfinite(input_coordinates).all(dim=-1, keepdim=True)
        joint_valid = (
            joint_valid & confidence_finite & (raw_confidence >= self.config.min_pose_confidence)
        )
        outside_frame = (input_coordinates.abs() > 1) & joint_valid
        if outside_frame.any():
            raise ValueError("valid tracked_pose coordinates must be in [-1, 1]")
        raw_coordinates = torch.where(joint_valid, torch.nan_to_num(input_coordinates), 0)
        confidence = raw_confidence * joint_valid
        joint_presence = joint_valid[..., 0]
        reference_weights = joint_presence[..., None].to(pose.dtype)
        hip_center, _ = self._weighted_center(raw_coordinates, reference_weights, (11, 12))
        shoulder_center, _ = self._weighted_center(raw_coordinates, reference_weights, (5, 6))
        all_center, all_valid = self._weighted_center(
            raw_coordinates,
            reference_weights,
            tuple(range(self.config.num_joints)),
        )
        hip_valid = (joint_presence[:, :, 11] & joint_presence[:, :, 12])[..., None, None]
        shoulder_valid = (joint_presence[:, :, 5] & joint_presence[:, :, 6])[..., None, None]
        hip_center = hip_center[:, :, 0]
        shoulder_center = shoulder_center[:, :, 0]
        all_center = all_center[:, :, 0]
        hip_valid = hip_valid[:, :, 0, 0]
        shoulder_valid = shoulder_valid[:, :, 0, 0]
        all_valid = all_valid[:, :, 0, 0]
        if not all_valid.any(dim=1).all():
            raise ValueError("Each pose sequence must contain at least one valid skeleton frame")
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
        root = interpolate_missing(root_source, root_source_valid)
        root_supported = bounded_interpolation_valid(
            root_source_valid, self.config.max_root_gap_frames
        )
        root_valid = all_valid & root_supported & reliable_reference[:, None]

        shoulder_width = (raw_coordinates[:, :, 5] - raw_coordinates[:, :, 6]).norm(dim=-1)
        hip_width = (raw_coordinates[:, :, 11] - raw_coordinates[:, :, 12]).norm(dim=-1)
        joint_valid = joint_presence & root_supported[:, :, None]
        confidence = confidence * root_supported[:, :, None, None]
        shoulder_pair = joint_valid[:, :, 5] & joint_valid[:, :, 6]
        hip_pair = joint_valid[:, :, 11] & joint_valid[:, :, 12]
        shoulder_coverage = shoulder_pair.sum(dim=1)
        hip_coverage = hip_pair.sum(dim=1)
        use_shoulder_scale = (shoulder_coverage > 0) & (2 * shoulder_coverage >= hip_coverage)
        canonical_width = torch.where(use_shoulder_scale[:, None], shoulder_width, hip_width)
        canonical_width_valid = torch.where(use_shoulder_scale[:, None], shoulder_pair, hip_pair)
        widths = torch.where(canonical_width_valid, canonical_width, torch.nan)
        scale = torch.nanmedian(widths, dim=1).values
        scale = torch.nan_to_num(scale, nan=1.0).clamp_min(0.05)
        has_scale = canonical_width_valid.any(dim=1)
        scale_fill_valid = canonical_width_valid | ~has_scale[:, None]
        scale_source = torch.where(canonical_width_valid, canonical_width, scale[:, None])
        frame_scale = interpolate_missing(scale_source[..., None], scale_fill_valid)[..., 0]
        frame_scale_valid = root_valid & has_scale[:, None]

        coordinates = (raw_coordinates - root[:, :, None]) / scale[:, None, None, None]
        velocity = torch.zeros_like(coordinates)
        velocity_valid = torch.zeros_like(joint_valid)
        velocity_valid[:, 1:] = joint_valid[:, 1:] & joint_valid[:, :-1]
        velocity[:, 1:] = torch.where(
            velocity_valid[:, 1:, :, None],
            coordinates[:, 1:] - coordinates[:, :-1],
            0,
        )
        acceleration = torch.zeros_like(coordinates)
        acceleration_valid = torch.zeros_like(joint_valid)
        acceleration_valid[:, 2:] = velocity_valid[:, 2:] & velocity_valid[:, 1:-1]
        acceleration[:, 2:] = torch.where(
            acceleration_valid[:, 2:, :, None],
            velocity[:, 2:] - velocity[:, 1:-1],
            0,
        )
        root_center = self._smooth_masked(root, root_valid, self.config.root_smoothing_frames)
        frame_scale = self._smooth_masked(
            frame_scale[..., None],
            frame_scale_valid,
            self.config.root_smoothing_frames,
        )[..., 0].clamp_min(1e-4)
        root_velocity = torch.zeros_like(root_center)
        root_velocity_valid = torch.zeros_like(root_valid)
        root_velocity_valid[:, 1:] = root_valid[:, 1:] & root_valid[:, :-1]
        root_velocity[:, 1:] = torch.where(
            root_velocity_valid[:, 1:, None],
            (root_center[:, 1:] - root_center[:, :-1]) * self.config.fps / scale[:, None, None],
            0,
        )
        root_acceleration = torch.zeros_like(root_center)
        root_acceleration_valid = torch.zeros_like(root_valid)
        root_acceleration_valid[:, 2:] = root_velocity_valid[:, 2:] & root_velocity_valid[:, 1:-1]
        root_acceleration[:, 2:] = torch.where(
            root_acceleration_valid[:, 2:, None],
            (root_velocity[:, 2:] - root_velocity[:, 1:-1]) * self.config.fps,
            0,
        )
        scale_velocity = torch.zeros_like(frame_scale)
        scale_velocity_valid = torch.zeros_like(frame_scale_valid)
        scale_velocity_valid[:, 1:] = frame_scale_valid[:, 1:] & frame_scale_valid[:, :-1]
        scale_velocity[:, 1:] = torch.where(
            scale_velocity_valid[:, 1:],
            (frame_scale[:, 1:].log() - frame_scale[:, :-1].log()) * self.config.fps,
            0,
        )
        root_input = torch.cat(
            (
                root_velocity,
                root_acceleration,
                scale_velocity[..., None],
                root_valid[..., None].to(pose.dtype),
            ),
            dim=-1,
        )
        root_features = self.root_projection(root_input) + self.root_embedding
        root_features = torch.where(
            root_valid[..., None], root_features, torch.zeros_like(root_features)
        )
        features = torch.cat((coordinates, velocity, acceleration, confidence), dim=-1)
        joints = self.joint_projection(features) + self.joint_embedding[None, None]

        weights = self.membership[None, None] * confidence.transpose(2, 3)
        denominator = weights.sum(dim=-1)
        part_valid = denominator > 1e-4
        part_features = torch.einsum("btpv,btvd->btpd", weights, joints)
        part_features = part_features / denominator.clamp_min(1e-4)[..., None]
        part_features = part_features + self.part_embedding[None, None]
        part_features = torch.where(
            part_valid[..., None], part_features, torch.zeros_like(part_features)
        )

        hierarchy_sources = torch.cat((part_features, root_features[:, :, None]), dim=2)
        hierarchy_valid = torch.cat((part_valid, root_valid[:, :, None]), dim=2)
        parent_message = torch.einsum(
            "ps,btsd->btpd", self.hierarchy_parent_matrix, hierarchy_sources
        )
        parent_valid = (
            torch.einsum(
                "ps,bts->btp",
                self.hierarchy_parent_matrix,
                hierarchy_valid.to(part_features.dtype),
            )
            > 0
        )
        child_message = torch.einsum("pc,btcd->btpd", self.hierarchy_child_matrix, part_features)
        child_valid = (
            torch.einsum(
                "pc,btc->btp",
                self.hierarchy_child_matrix,
                part_valid.to(part_features.dtype),
            )
            > 0
        )
        parent_message = self.hierarchy_parent_projection(parent_message)
        child_message = self.hierarchy_child_projection(child_message)
        parent_message = torch.where(
            parent_valid[..., None], parent_message, torch.zeros_like(parent_message)
        )
        child_message = torch.where(
            child_valid[..., None], child_message, torch.zeros_like(child_message)
        )
        part_features = part_features + (
            self.hierarchy_parent_gate.tanh()[None, None, :, None] * parent_message
            + self.hierarchy_child_gate.tanh()[None, None, :, None] * child_message
        )
        part_features = torch.where(
            part_valid[..., None], part_features, torch.zeros_like(part_features)
        )
        part_centers = torch.einsum("btpv,btvc->btpc", weights, raw_coordinates)
        part_centers = part_centers / denominator.clamp_min(1e-4)[..., None]
        part_centers = torch.where(part_valid[..., None], part_centers, root[:, :, None])
        frame_valid = all_valid.squeeze(-1).squeeze(-1)
        if not frame_valid.any(dim=1).all():
            raise ValueError("Each pose sequence must contain at least one valid skeleton frame")
        return part_features, part_centers, part_valid, root_features, root_valid

    def _slice(
        self,
        features: torch.Tensor,
        valid: torch.Tensor,
        spec: TemporalSlice,
        scale_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        history = features[:, -spec.history_frames :]
        history_valid = valid[:, -spec.history_frames :]
        batch, _, parts, dim = history.shape
        chunks = history.reshape(batch, spec.num_slices, spec.slice_frames, parts, dim)
        chunk_valid = history_valid.reshape(batch, spec.num_slices, spec.slice_frames, parts)
        count = chunk_valid.sum(dim=2, keepdim=False).clamp_min(1)[..., None]
        mean = (chunks * chunk_valid[..., None]).sum(dim=2) / count
        maximum = chunks.masked_fill(~chunk_valid[..., None], torch.finfo(chunks.dtype).min).amax(
            dim=2
        )
        maximum = torch.where(chunk_valid.any(dim=2)[..., None], maximum, torch.zeros_like(maximum))
        slice_valid = chunk_valid.any(dim=2)
        state = self.slice_projection(torch.cat((mean, maximum), dim=-1))
        state = torch.where(slice_valid[..., None], state, torch.zeros_like(state))
        velocity = torch.zeros_like(state)
        velocity_valid = torch.zeros_like(slice_valid)
        velocity_valid[:, 1:] = slice_valid[:, 1:] & slice_valid[:, :-1]
        velocity[:, 1:] = torch.where(
            velocity_valid[:, 1:, :, None], state[:, 1:] - state[:, :-1], 0
        )
        acceleration = torch.zeros_like(state)
        acceleration_valid = torch.zeros_like(slice_valid)
        acceleration_valid[:, 2:] = velocity_valid[:, 2:] & velocity_valid[:, 1:-1]
        acceleration[:, 2:] = torch.where(
            acceleration_valid[:, 2:, :, None],
            velocity[:, 2:] - velocity[:, 1:-1],
            0,
        )
        tokens = self.transition_projection(torch.cat((state, velocity, acceleration), dim=-1))
        center_indices = (
            features.shape[1]
            - spec.history_frames
            + torch.arange(
                spec.num_slices,
                device=features.device,
                dtype=features.dtype,
            )
            * spec.slice_frames
            + (spec.slice_frames - 1) / 2
        )
        centers = _relative_frame_times(
            center_indices,
            features.shape[1],
            self.config.fps,
        )
        tokens = tokens + self.time_embedding(centers)[None, :, None]
        tokens = tokens + self.scale_embedding[scale_index][None, None, None]
        tokens = torch.where(slice_valid[..., None], tokens, torch.zeros_like(tokens))
        token_time_centers = centers[:, None].expand(-1, parts).flatten()
        return tokens.flatten(1, 2), slice_valid.flatten(1), token_time_centers

    def forward(self, pose: torch.Tensor, horizon: torch.Tensor) -> dict[str, torch.Tensor]:
        if pose.ndim != 4 or pose.shape[2:] != (
            self.config.num_joints,
            self.config.pose_channels,
        ):
            expected = (self.config.num_joints, self.config.pose_channels)
            raise ValueError(f"pose must have shape [B, T, {expected[0]}, {expected[1]}]")
        if pose.shape[1] < self.config.observation_frames:
            raise ValueError(
                f"Expected at least {self.config.observation_frames} pose frames, "
                f"received {pose.shape[1]}"
            )
        model_parameter = self.joint_projection[0].weight
        if pose.device != model_parameter.device:
            raise ValueError("pose and skeleton encoder must be on the same device")
        pose = pose[:, -self.config.observation_frames :].to(dtype=model_parameter.dtype)
        horizon = horizon.reshape(-1).to(device=pose.device, dtype=pose.dtype)
        if horizon.shape[0] != pose.shape[0]:
            raise ValueError("horizon must contain one value per sample")

        part_features, part_centers, part_valid, root_features, root_valid = self._pose_features(
            pose
        )
        part_groups = [
            self._slice(part_features, part_valid, spec, i)
            for i, spec in enumerate(self.config.slices)
        ]
        root_groups = [
            self._slice(root_features[:, :, None], root_valid[:, :, None], spec, i)
            for i, spec in enumerate(self.config.slices)
        ]
        groups = part_groups + root_groups
        tokens = torch.cat([group[0] for group in groups], dim=1)
        token_valid = torch.cat([group[1] for group in groups], dim=1)
        token_time_centers = torch.cat([group[2] for group in groups])
        token_scale_ids = torch.cat(
            [
                torch.full(
                    (group[0].shape[1],),
                    scale_index,
                    device=tokens.device,
                    dtype=torch.long,
                )
                for scale_index, group in enumerate(part_groups)
            ]
            + [
                torch.full(
                    (group[0].shape[1],),
                    scale_index,
                    device=tokens.device,
                    dtype=torch.long,
                )
                for scale_index, group in enumerate(root_groups)
            ]
        )
        if not token_valid.any(dim=1).all():
            raise ValueError("The final observation window contains no valid skeleton token")
        encoded = self.order_encoder(tokens, src_key_padding_mask=~token_valid)
        encoded = torch.where(token_valid[..., None], encoded, torch.zeros_like(encoded))
        query = self.horizon_embedding(horizon)
        attention_logits = torch.einsum("bd,bnd->bn", query, encoded) / math.sqrt(
            self.config.skeleton_dim
        )
        attention_logits = attention_logits.masked_fill(
            ~token_valid, torch.finfo(attention_logits.dtype).min
        )
        base_attention = attention_logits.softmax(dim=-1)
        token_semantics = F.normalize(self.token_semantic_projection(encoded), dim=-1)
        semantic_query = F.normalize(
            torch.einsum("bn,bne->be", base_attention, token_semantics), dim=-1
        )
        semantic_relevance = torch.einsum("bne,be->bn", token_semantics, semantic_query)
        attention_logits = attention_logits + semantic_relevance
        attention_logits = attention_logits.masked_fill(
            ~token_valid, torch.finfo(attention_logits.dtype).min
        )
        attention = attention_logits.softmax(dim=-1)
        intention = torch.einsum("bn,bnd->bd", attention, encoded)
        skeleton_semantic = F.normalize(
            torch.einsum("bn,bne->be", attention, token_semantics), dim=-1
        )
        scale_semantics = []
        scale_valid = []
        for scale_index in range(len(self.config.slices)):
            scale_mask = token_valid & (token_scale_ids[None] == scale_index)
            weights = attention * scale_mask
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            scale_semantics.append(
                F.normalize(torch.einsum("bn,bne->be", weights, token_semantics), dim=-1)
            )
            scale_valid.append(scale_mask.any(dim=-1))
        return {
            "tokens": encoded,
            "intention": intention,
            "semantic_query": semantic_query,
            "skeleton_semantic_embedding": skeleton_semantic,
            "token_attention": attention,
            "token_attention_logits": attention_logits,
            "token_scale_ids": token_scale_ids,
            "token_time_centers": token_time_centers,
            "scale_semantics": torch.stack(scale_semantics, dim=1),
            "scale_valid": torch.stack(scale_valid, dim=1),
            "part_features": part_features,
            "part_centers": part_centers,
            "part_valid": part_valid,
            "root_features": root_features,
            "root_valid": root_valid,
            "token_valid": token_valid,
        }


class FutureTransitionPredictor(nn.Module):
    """Predict future part-time changes from causal past skeleton tokens."""

    def __init__(self, config: SkeletonFutureConfig, num_parts: int) -> None:
        super().__init__()
        dim = config.skeleton_dim
        self.num_steps = config.future_transition_steps
        self.time_queries = nn.Parameter(torch.randn(self.num_steps, dim) * 0.02)
        self.horizon_embedding = ContinuousTimeEmbedding(dim)
        layer = nn.TransformerDecoderLayer(
            d_model=dim,
            nhead=config.num_heads,
            dim_feedforward=config.mlp_ratio * dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, config.future_layers)
        self.part_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_parts))
        self.pose_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * config.num_joints))
        nn.init.constant_(self.part_head[1].bias, -3.0)

    def forward(
        self,
        skeleton_tokens: torch.Tensor,
        intention: torch.Tensor,
        horizon: torch.Tensor,
        token_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        query = self.time_queries[None] + intention[:, None]
        query = query + self.horizon_embedding(horizon.reshape(-1))[:, None]
        decoded = self.decoder(
            query,
            skeleton_tokens,
            memory_key_padding_mask=~token_valid,
        )
        logits = self.part_head(decoded)
        future_pose_offsets = self.pose_head(decoded).reshape(
            decoded.shape[0], self.num_steps, -1, 2
        )
        hazards = logits.sigmoid()
        survival_before = torch.cumprod(
            torch.cat((torch.ones_like(hazards[:, :1]), 1 - hazards[:, :-1]), dim=1),
            dim=1,
        )
        onset_probabilities = hazards * survival_before
        part_activity = onset_probabilities.sum(dim=1)
        conditional = onset_probabilities / part_activity[:, None].clamp_min(1e-6)
        phases = torch.linspace(
            0,
            1,
            self.num_steps,
            device=logits.device,
            dtype=logits.dtype,
        )
        expected_phase = torch.einsum("btp,t->bp", conditional, phases)
        return {
            "hazard_logits": logits,
            "onset_probabilities": onset_probabilities,
            "part_activity": part_activity,
            "expected_phase": expected_phase,
            "future_pose_offsets": future_pose_offsets,
        }


class FutureViewPredictor(nn.Module):
    def __init__(self, config: SkeletonFutureConfig) -> None:
        super().__init__()
        dim = config.skeleton_dim
        self.scene_projection = nn.Linear(config.visual_dim, dim)
        self.scene_time_embedding = ContinuousTimeEmbedding(dim)
        self.horizon_embedding = ContinuousTimeEmbedding(dim)
        layer = nn.TransformerDecoderLayer(
            d_model=dim,
            nhead=config.num_heads,
            dim_feedforward=config.mlp_ratio * dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, config.future_layers)
        self.output_projection = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, config.visual_dim))

    def forward(
        self,
        skeleton_tokens: torch.Tensor,
        intention: torch.Tensor,
        scene_tokens: torch.Tensor,
        scene_times: torch.Tensor,
        horizon: torch.Tensor,
        token_valid: torch.Tensor,
    ) -> torch.Tensor:
        if scene_times.ndim == 1:
            scene_times = scene_times[None].expand(scene_tokens.shape[0], -1)
        if scene_times.shape != scene_tokens.shape[:2]:
            raise ValueError("scene_times must have shape [A] or [B, A]")
        scene_times = scene_times.to(device=scene_tokens.device, dtype=scene_tokens.dtype)
        scene_memory = self.scene_projection(scene_tokens) + self.scene_time_embedding(scene_times)
        memory = torch.cat((skeleton_tokens, scene_memory), dim=1)
        memory_valid = torch.cat(
            (
                token_valid,
                torch.ones(
                    scene_tokens.shape[:2],
                    device=scene_tokens.device,
                    dtype=torch.bool,
                ),
            ),
            dim=1,
        )
        query = intention + self.horizon_embedding(horizon.reshape(-1))
        decoded = self.decoder(
            query[:, None], memory, memory_key_padding_mask=~memory_valid
        ).squeeze(1)
        return self.output_projection(decoded)


class ObjectRouter(nn.Module):
    def __init__(
        self,
        visual_dim: int,
        temperature: float = 0.1,
        local_radius: int = 1,
        spatial_sigma: float = 0.5,
    ) -> None:
        super().__init__()
        if visual_dim < 1:
            raise ValueError("visual_dim must be positive")
        if not math.isfinite(temperature) or temperature <= 0 or local_radius < 0:
            raise ValueError("temperature must be positive and local_radius non-negative")
        if not math.isfinite(spatial_sigma) or spatial_sigma <= 0:
            raise ValueError("spatial_sigma must be positive")
        self.temperature = temperature
        self.local_radius = local_radius
        self.spatial_sigma = spatial_sigma
        self.query_projection = nn.Linear(visual_dim, visual_dim)
        self.key_projection = nn.Linear(visual_dim, visual_dim)

    def forward(
        self,
        future_view: torch.Tensor,
        patch_tokens: torch.Tensor,
        grid_size: tuple[int, int],
        motion_paths: torch.Tensor,
        motion_weights: torch.Tensor,
        patch_valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if future_view.ndim != 2:
            raise ValueError("future_view must have shape [B, D]")
        if patch_tokens.ndim != 4:
            raise ValueError("patch_tokens must have shape [B, A, N, D]")
        height, width = grid_size
        if height < 1 or width < 1:
            raise ValueError("grid_size dimensions must be positive")
        if future_view.shape[0] != patch_tokens.shape[0]:
            raise ValueError("future_view and patch_tokens batch sizes differ")
        if future_view.shape[1] != self.query_projection.in_features:
            raise ValueError("future_view feature size does not match visual_dim")
        if patch_tokens.shape[-1] != self.key_projection.in_features:
            raise ValueError("patch token feature size does not match visual_dim")
        if patch_tokens.shape[2] != height * width:
            raise ValueError("grid_size does not match patch count")
        if patch_valid_mask is None:
            patch_valid_mask = torch.ones(
                patch_tokens.shape[0], height * width, device=patch_tokens.device, dtype=torch.bool
            )
        elif patch_valid_mask.shape == (patch_tokens.shape[0], height, width):
            patch_valid_mask = patch_valid_mask.flatten(1)
        if (
            patch_valid_mask.shape != (patch_tokens.shape[0], height * width)
            or patch_valid_mask.dtype != torch.bool
        ):
            raise ValueError("patch_valid_mask must be boolean [B,H,W] or [B,N]")
        patch_valid_mask = patch_valid_mask.to(device=patch_tokens.device)
        if not patch_valid_mask.any(dim=-1).all():
            raise ValueError("each sample needs at least one valid scene patch")
        if motion_paths.ndim != 4 or motion_paths.shape[0] != patch_tokens.shape[0]:
            raise ValueError("motion_paths must have shape [B, K, P, 2]")
        if motion_paths.shape[-1] != 2 or motion_weights.shape != motion_paths.shape[:-1]:
            raise ValueError("motion_weights must have shape [B, K, P]")
        if not torch.isfinite(motion_paths).all() or not torch.isfinite(motion_weights).all():
            raise ValueError("motion paths and weights must be finite")
        if (motion_weights < 0).any() or not (motion_weights > 0).any(dim=(1, 2)).all():
            raise ValueError("each sample needs non-negative motion weights")
        query = F.normalize(self.query_projection(future_view), dim=-1)
        keys = F.normalize(self.key_projection(patch_tokens), dim=-1)
        logits = torch.einsum("bd,band->ban", query, keys) / self.temperature
        ys = torch.linspace(
            -1 + 1 / height,
            1 - 1 / height,
            height,
            device=patch_tokens.device,
            dtype=patch_tokens.dtype,
        )
        xs = torch.linspace(
            -1 + 1 / width,
            1 - 1 / width,
            width,
            device=patch_tokens.device,
            dtype=patch_tokens.dtype,
        )
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coordinates = torch.stack((grid_x, grid_y), dim=-1).reshape(-1, 2)
        isotropic_coordinates = normalized_xy_to_isotropic(coordinates, grid_size)
        isotropic_motion_paths = normalized_xy_to_isotropic(motion_paths, grid_size)
        distance_squared = (
            (isotropic_coordinates[None, :, None, None] - isotropic_motion_paths[:, None])
            .square()
            .sum(dim=-1)
        )
        normalized_weights = motion_weights / motion_weights.sum(
            dim=(1, 2), keepdim=True
        ).clamp_min(1e-8)
        spatial_prior = torch.logsumexp(
            normalized_weights[:, None].clamp_min(1e-8).log()
            - distance_squared / (2 * self.spatial_sigma**2),
            dim=(2, 3),
        )
        spatial_prior = spatial_prior[:, None].expand(-1, patch_tokens.shape[1], -1)
        logits = logits + spatial_prior
        logits = logits.masked_fill(
            ~patch_valid_mask[:, None], torch.finfo(logits.dtype).min
        )
        attention = logits.softmax(dim=-1)
        patch_ids = torch.arange(height * width, device=patch_tokens.device)
        peak = attention.argmax(dim=-1)
        row_distance = (patch_ids[None, None] // width - peak[..., None] // width).abs()
        column_distance = (patch_ids[None, None] % width - peak[..., None] % width).abs()
        local = (row_distance <= self.local_radius) & (column_distance <= self.local_radius)
        local_attention = attention * local
        local_attention = local_attention / local_attention.sum(dim=-1, keepdim=True)
        local_centers = torch.einsum("ban,nc->bac", local_attention, coordinates)
        soft_centers = torch.einsum("ban,nc->bac", attention, coordinates)
        centers = soft_centers + (local_centers - soft_centers).detach()
        isotropic_local_centers = normalized_xy_to_isotropic(local_centers, grid_size)
        local_distance_squared = (
            (isotropic_coordinates[None, None] - isotropic_local_centers[:, :, None])
            .square()
            .sum(dim=-1)
        )
        spread = torch.sqrt(
            torch.einsum("ban,ban->ba", local_attention, local_distance_squared).clamp_min(1e-8)
        )
        return {
            "logits": logits,
            "attention": attention,
            "centers": centers,
            "spread": spread,
            "spatial_prior": spatial_prior,
        }


class TubeCropper(nn.Module):
    def __init__(self, crop_size: int, crop_fraction: float) -> None:
        super().__init__()
        if crop_size < 1:
            raise ValueError("crop_size must be positive")
        if not math.isfinite(crop_fraction) or not 0 < crop_fraction <= 1:
            raise ValueError("crop_fraction must be in (0, 1]")
        self.crop_size = crop_size
        self.crop_fraction = crop_fraction

    def forward(
        self,
        video: torch.Tensor,
        centers: torch.Tensor,
        scales: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if video.ndim != 5 or video.shape[2] != 3 or centers.ndim != 3 or centers.shape[-1] != 2:
            raise ValueError("video must be [B,T,3,H,W] and centers must be [B,A,2]")
        if video.shape[1] == 0 or centers.shape[1] == 0:
            raise ValueError("video and centers must contain at least one time step")
        if not video.is_floating_point() or not centers.is_floating_point():
            raise ValueError("video and centers must be floating point")
        batch, frames, channels, height, width = video.shape
        if centers.shape[0] != batch:
            raise ValueError("video and centers batch sizes differ")
        if scales is None:
            scales = torch.full(
                centers.shape[:2],
                self.crop_fraction,
                device=centers.device,
                dtype=centers.dtype,
            )
        if scales.shape != centers.shape[:2]:
            raise ValueError("scales must have shape [B,A]")
        if not torch.isfinite(scales).all() or ((scales <= 0) | (scales > 1)).any():
            raise ValueError("scales must be finite and in (0, 1]")
        path = F.interpolate(
            centers.transpose(1, 2), size=frames, mode="linear", align_corners=True
        ).transpose(1, 2)
        frame_scales = F.interpolate(
            scales[:, None], size=frames, mode="linear", align_corners=True
        )[:, 0]
        offsets = torch.linspace(
            -1,
            1,
            self.crop_size,
            device=video.device,
            dtype=video.dtype,
        )
        grid_y, grid_x = torch.meshgrid(offsets, offsets, indexing="ij")
        grid = torch.stack((grid_x, grid_y), dim=-1)[None, None]
        x_scale = frame_scales * (max(height - 1, 1) / max(width - 1, 1))
        frame_scales_xy = torch.stack((x_scale, frame_scales), dim=-1)
        grid = grid * frame_scales_xy[:, :, None, None]
        grid = grid + path[:, :, None, None]
        crops = F.grid_sample(
            video.flatten(0, 1),
            grid.reshape(batch * frames, self.crop_size, self.crop_size, 2),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        crops = crops.reshape(batch, frames, channels, self.crop_size, self.crop_size)
        return crops.permute(0, 2, 1, 3, 4).contiguous()


class HandSelector(nn.Module):
    """Choose one active hand using only student-predicted future state."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(2 * dim + 8),
            nn.Linear(2 * dim + 8, dim),
            nn.GELU(),
            nn.Linear(dim, 2),
        )

    def forward(
        self,
        intention: torch.Tensor,
        horizon_embedding: torch.Tensor,
        activity: torch.Tensor,
        phase: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if activity.shape != phase.shape or activity.shape[-1] != 4:
            raise ValueError("hand selector activity and phase must have shape [B,4]")
        logits = self.network(torch.cat((intention, horizon_embedding, activity, phase), dim=-1))
        probabilities = logits.softmax(dim=-1)
        hard = F.one_hot(probabilities.argmax(dim=-1), 2).to(probabilities.dtype)
        straight_through = probabilities + (hard - probabilities).detach()
        return {
            "hand_selection_logits": logits,
            "hand_selection_probs": probabilities,
            "hand_selection_st": straight_through,
        }


class HandForecastHead(nn.Module):
    def __init__(self, config: SkeletonFutureConfig) -> None:
        super().__init__()
        dim = config.skeleton_dim
        self.coarse_projection = nn.Linear(2 * config.future_transition_steps, dim)
        self.input_projection = nn.Sequential(
            nn.LayerNorm(2 * config.video_dim + 3 * dim),
            nn.Linear(2 * config.video_dim + 3 * dim, dim),
            nn.GELU(),
        )
        self.feature_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU())
        self.residual_head = nn.Linear(dim, 2 * config.future_transition_steps)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        self.num_steps = config.future_transition_steps

    def forward(
        self,
        hand_features: torch.Tensor,
        object_features: torch.Tensor,
        intention: torch.Tensor,
        horizon_embedding: torch.Tensor,
        coarse_wrist: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        coarse = self.coarse_projection(coarse_wrist.flatten(1))
        hidden = self.input_projection(
            torch.cat(
                (hand_features, object_features, intention, horizon_embedding, coarse), dim=-1
            )
        )
        feature = self.feature_head(hidden)
        residual = self.residual_head(feature).reshape(-1, self.num_steps, 2)
        return feature, residual


class HandObjectInteractionRefiner(nn.Module):
    def __init__(self, config: SkeletonFutureConfig) -> None:
        super().__init__()
        dim = config.skeleton_dim
        self.object_projection = nn.Linear(config.video_dim, dim)
        self.body_projection = nn.Linear(config.video_dim, dim)
        self.motion_projection = nn.Linear(2 * config.future_transition_steps, dim)
        self.attention = nn.MultiheadAttention(dim, config.num_heads, batch_first=True)
        self.output = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, config.mlp_ratio * dim),
            nn.GELU(),
            nn.Linear(config.mlp_ratio * dim, dim),
        )

    def forward(
        self,
        hand_future_feature: torch.Tensor,
        object_feature: torch.Tensor,
        body_feature: torch.Tensor,
        refined_wrist: torch.Tensor,
    ) -> torch.Tensor:
        key_value = torch.stack(
            (
                self.object_projection(object_feature),
                self.body_projection(body_feature),
                self.motion_projection(refined_wrist.flatten(1)),
            ),
            dim=1,
        )
        attended, _ = self.attention(
            hand_future_feature[:, None], key_value, key_value, need_weights=False
        )
        hidden = hand_future_feature + attended[:, 0]
        return hidden + self.output(hidden)


class SkeletonFutureAnticipator(nn.Module):
    """Past 2D skeleton and exo RGB student with training-only future teachers.

    ``local_video_encoder`` owns backbone-specific preprocessing and must map
    ``[N, 3, T, H, W]`` routed tubes to ``[N, config.video_dim]`` features.
    """

    def __init__(
        self,
        config: SkeletonFutureConfig | None = None,
        *,
        scene_encoder: nn.Module,
        local_video_encoder: nn.Module,
        class_text_embeddings: torch.Tensor,
        parts: tuple[PartDefinition, ...] | None = None,
    ) -> None:
        super().__init__()
        if config is None:
            if class_text_embeddings.ndim != 2:
                raise ValueError("class_text_embeddings must have shape [classes, semantic_dim]")
            config = SkeletonFutureConfig(num_classes=class_text_embeddings.shape[0])
        self.config = config
        self._validate_class_text_embeddings(class_text_embeddings)
        self.register_buffer(
            "class_text_embeddings",
            F.normalize(class_text_embeddings.detach().to(dtype=torch.float32), dim=-1),
        )
        self.scene_encoder = scene_encoder
        self.local_video_encoder = local_video_encoder
        self.skeleton_encoder = SkeletonTransitionEncoder(self.config, parts)
        self.future_transition = FutureTransitionPredictor(
            self.config, self.skeleton_encoder.num_parts + 1
        )
        self.future_predictor = FutureViewPredictor(self.config)
        self.object_router = ObjectRouter(
            self.config.visual_dim, spatial_sigma=self.config.object_prior_sigma
        )
        self.cropper = TubeCropper(self.config.crop_size, self.config.crop_fraction)
        self.horizon_embedding = ContinuousTimeEmbedding(self.config.skeleton_dim)
        self.body_route_horizon = ContinuousTimeEmbedding(self.config.skeleton_dim)
        self.transition_fusion = nn.Sequential(
            nn.LayerNorm(2 * (self.skeleton_encoder.num_parts + 1)),
            nn.Linear(
                2 * (self.skeleton_encoder.num_parts + 1),
                self.config.skeleton_dim,
            ),
            nn.GELU(),
        )
        fusion_input = 2 * self.config.video_dim + 2 * self.config.skeleton_dim
        self.fusion = nn.Sequential(
            nn.LayerNorm(fusion_input),
            nn.Linear(fusion_input, 2 * self.config.skeleton_dim),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(2 * self.config.skeleton_dim, self.config.skeleton_dim),
            nn.GELU(),
        )
        self.semantic_projector = nn.Sequential(
            nn.LayerNorm(self.config.skeleton_dim),
            nn.Linear(self.config.skeleton_dim, self.config.semantic_dim),
        )
        self.routed_semantic_projector = nn.Sequential(
            nn.LayerNorm(2 * self.config.video_dim),
            nn.Linear(2 * self.config.video_dim, self.config.semantic_dim),
        )
        if self.config.hand_refinement == "rgb-forecast":
            part_indices = {
                part.name: index for index, part in enumerate(self.skeleton_encoder.parts)
            }
            required_hand_parts = ("left_wrist", "right_wrist", "left_elbow", "right_elbow")
            if any(name not in part_indices for name in required_hand_parts):
                raise ValueError("hand refinement requires left/right wrist and elbow parts")
            self.hand_part_indices = tuple(part_indices[name] for name in required_hand_parts)
            self.hand_selector = HandSelector(self.config.skeleton_dim)
            self.hand_cropper = TubeCropper(self.config.crop_size, self.config.hand_crop_fraction)
            self.hand_forecast = HandForecastHead(self.config)
            self.hoi_refiner = HandObjectInteractionRefiner(self.config)
            self.hoi_projection = nn.Linear(self.config.skeleton_dim, self.config.skeleton_dim)
            self.hand_gate = nn.Sequential(
                nn.LayerNorm(2 * self.config.skeleton_dim),
                nn.Linear(2 * self.config.skeleton_dim, self.config.skeleton_dim),
                nn.GELU(),
                nn.Linear(self.config.skeleton_dim, 1),
            )
            self.hand_semantic_projector = nn.Sequential(
                nn.LayerNorm(self.config.skeleton_dim),
                nn.Linear(self.config.skeleton_dim, self.config.semantic_dim),
            )
        if self.config.freeze_scene_encoder:
            self.scene_encoder.requires_grad_(False)
            self.scene_encoder.eval()

    def train(self, mode: bool = True) -> SkeletonFutureAnticipator:
        super().train(mode)
        if self.config.freeze_scene_encoder:
            self.scene_encoder.eval()
        if mode:
            freeze_batchnorm_running_stats(self.local_video_encoder)
        return self

    def _validate_class_text_embeddings(self, embeddings: torch.Tensor) -> None:
        expected = (self.config.num_classes, self.config.semantic_dim)
        if embeddings.shape != expected:
            raise ValueError(f"class_text_embeddings must have shape {expected}")
        if not embeddings.is_floating_point() or not torch.isfinite(embeddings).all():
            raise ValueError("class_text_embeddings must be finite floating point values")
        if (embeddings.norm(dim=-1) <= 1e-8).any():
            raise ValueError("class_text_embeddings must not contain zero vectors")

    def _scene_features(self, video: torch.Tensor) -> dict[str, Any]:
        if self.config.freeze_scene_encoder:
            with torch.no_grad():
                return self.scene_encoder(video)
        return self.scene_encoder(video)

    def _selected_hand_route(
        self,
        tracked_pose: torch.Tensor,
        selection: torch.Tensor,
        image_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pose = tracked_pose[:, -self.config.observation_frames :]
        valid = (
            torch.isfinite(pose[..., :2]).all(dim=-1)
            & torch.isfinite(pose[..., 2])
            & (pose[..., 2] >= self.config.min_pose_confidence)
        )
        routes = []
        scales = []
        route_support = []
        for wrist, elbow in ((9, 7), (10, 8)):
            wrist_valid = valid[..., wrist]
            elbow_valid = valid[..., elbow]
            support = wrist_valid | elbow_valid
            centers = torch.where(
                wrist_valid[..., None], pose[..., wrist, :2], pose[..., elbow, :2]
            )
            safe_support = support.clone()
            empty = ~safe_support.any(dim=1)
            safe_support[empty, 0] = True
            centers = centers.clone()
            centers[empty, 0] = 0
            centers = interpolate_missing(centers, safe_support)
            bounded = bounded_interpolation_valid(support, self.config.max_root_gap_frames)
            centers = torch.where(bounded[..., None], centers, torch.zeros_like(centers))
            forearm_valid = wrist_valid & elbow_valid
            forearm = normalized_xy_to_isotropic(
                pose[..., wrist, :2] - pose[..., elbow, :2], image_size
            ).norm(dim=-1)
            scale = torch.where(
                forearm_valid,
                2 * forearm,
                torch.full_like(forearm, self.config.hand_crop_fraction),
            ).clamp(self.config.hand_min_crop_fraction, self.config.hand_crop_fraction)
            routes.append(centers)
            scales.append(scale)
            route_support.append(bounded.float().mean(dim=1))
        route_stack = torch.stack(routes, dim=1)
        scale_stack = torch.stack(scales, dim=1)
        centers = torch.einsum("bh,bhtc->btc", selection, route_stack)
        selected_scales = torch.einsum("bh,bht->bt", selection, scale_stack)
        selected_support = torch.einsum("bh,bh->b", selection, torch.stack(route_support, dim=1))
        selected_valid = selected_support > 0
        centers = torch.where(selected_valid[:, None, None], centers, torch.zeros_like(centers))
        selected_scales = torch.where(
            selected_valid[:, None],
            selected_scales,
            torch.full_like(selected_scales, self.config.hand_crop_fraction),
        )
        return centers, selected_scales, selected_support

    def forward(
        self,
        exo_video: torch.Tensor,
        tracked_pose: torch.Tensor,
        horizon: torch.Tensor,
        future_ego_video: torch.Tensor | None = None,
        future_ego_valid: torch.Tensor | None = None,
        scene_patch_valid: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if exo_video.ndim == 6:
            batch, horizons = exo_video.shape[:2]
            if horizons != 4 or horizon.shape != (batch, 4):
                raise ValueError("annotation inputs require shapes [B,4,...] and horizon [B,4]")
            required = torch.tensor(
                (0.5, 1.0, 2.0, 4.0), device=horizon.device, dtype=horizon.dtype
            )
            if not torch.allclose(horizon, required[None].expand_as(horizon), atol=0, rtol=0):
                raise ValueError("every annotation item must contain fixed ordered horizons")
            flat_outputs = self.forward(
                exo_video.flatten(0, 1),
                tracked_pose.flatten(0, 1),
                horizon.flatten(),
                future_ego_video.flatten(0, 1) if future_ego_video is not None else None,
                future_ego_valid.flatten(0, 1) if future_ego_valid is not None else None,
                scene_patch_valid.flatten(0, 1) if scene_patch_valid is not None else None,
            )
            return {
                name: value.reshape(batch, horizons, *value.shape[1:])
                if isinstance(value, torch.Tensor)
                and value.ndim > 0
                and value.shape[0] == batch * horizons
                else value
                for name, value in flat_outputs.items()
            }
        if exo_video.ndim != 5 or exo_video.shape[2] != 3:
            raise ValueError("exo_video must have shape [B, T, 3, H, W]")
        if exo_video.shape[1] < self.config.scout_frames:
            raise ValueError("exo_video does not contain enough scout frames")
        if not exo_video.is_floating_point():
            raise ValueError("exo_video must be floating point RGB in [0, 1]")
        if not torch.isfinite(exo_video).all() or ((exo_video < 0) | (exo_video > 1)).any():
            raise ValueError("exo_video must contain finite RGB values in [0, 1]")
        if tracked_pose.ndim != 4 or tracked_pose.shape[2:] != (
            self.config.num_joints,
            self.config.pose_channels,
        ):
            raise ValueError("tracked_pose must have shape [B, T, 17, 3]")
        if not tracked_pose.is_floating_point():
            raise ValueError("tracked_pose must be floating point")
        if tracked_pose.shape[0] != exo_video.shape[0]:
            raise ValueError("exo_video and tracked_pose batch sizes differ")
        if tracked_pose.device != exo_video.device:
            raise ValueError("exo_video and tracked_pose must be on the same device")
        model_parameter = self.semantic_projector[1].weight
        if exo_video.device != model_parameter.device:
            raise ValueError("model and inputs must be on the same device")
        model_dtype = model_parameter.dtype
        exo_video = exo_video.to(dtype=model_dtype)
        tracked_pose = tracked_pose.to(dtype=model_dtype)
        horizon = horizon.reshape(-1).to(device=exo_video.device, dtype=model_dtype)
        if horizon.shape[0] != exo_video.shape[0]:
            raise ValueError("horizon must contain one value per sample")
        if not torch.isfinite(horizon).all() or (horizon < 0.5).any():
            raise ValueError("horizon values must be finite and at least 0.5 seconds")
        if future_ego_valid is not None and future_ego_video is None:
            raise ValueError("future_ego_valid requires future_ego_video")

        safe_future_ego_video = None
        if future_ego_video is not None:
            if future_ego_video.ndim != 5 or future_ego_video.shape[2] != 3:
                raise ValueError("future_ego_video must have shape [B, T, 3, H, W]")
            if future_ego_video.shape[1] == 0 or not future_ego_video.is_floating_point():
                raise ValueError("future_ego_video must contain floating point RGB frames")
            if future_ego_video.shape[0] != exo_video.shape[0]:
                raise ValueError("exo_video and future_ego_video batch sizes differ")
            if future_ego_video.device != exo_video.device:
                raise ValueError("exo_video and future_ego_video must be on the same device")
            if future_ego_valid is None:
                future_ego_valid = torch.ones(
                    future_ego_video.shape[:2],
                    device=future_ego_video.device,
                    dtype=torch.bool,
                )
            elif future_ego_valid.shape != future_ego_video.shape[:2]:
                raise ValueError("future_ego_valid must have shape [B, T]")
            elif future_ego_valid.dtype != torch.bool:
                raise ValueError("future_ego_valid must be boolean")
            future_ego_valid = future_ego_valid.to(device=future_ego_video.device)
            valid_pixels = future_ego_valid[:, :, None, None, None]
            invalid_values = ~torch.isfinite(future_ego_video) | (
                (future_ego_video < 0) | (future_ego_video > 1)
            )
            if (valid_pixels & invalid_values).any():
                raise ValueError("valid future ego frames must contain RGB in [0, 1]")
            future_ego_video = future_ego_video.to(dtype=model_dtype)
            safe_future_ego_video = torch.where(
                valid_pixels, future_ego_video, torch.zeros_like(future_ego_video)
            )

        skeleton = self.skeleton_encoder(tracked_pose, horizon)
        future_transition = self.future_transition(
            skeleton["tokens"],
            skeleton["intention"],
            horizon,
            skeleton["token_valid"],
        )
        transition_descriptor = torch.cat(
            (
                future_transition["part_activity"],
                future_transition["part_activity"] * future_transition["expected_phase"],
            ),
            dim=-1,
        )
        transition_embedding = self.transition_fusion(transition_descriptor)
        route_query = (
            skeleton["intention"] + self.body_route_horizon(horizon) + transition_embedding
        )
        route_logits = torch.einsum(
            "bd,btpd->btp", route_query, skeleton["part_features"]
        ) / math.sqrt(self.config.skeleton_dim)
        route_logits = route_logits + self.config.transition_prior_weight * torch.log(
            future_transition["part_activity"][
                :, None, : self.skeleton_encoder.num_parts
            ].clamp_min(1e-6)
        )
        part_valid = skeleton["part_valid"]
        route_logits = route_logits.masked_fill(~part_valid, torch.finfo(route_logits.dtype).min)
        route_valid = part_valid.any(dim=-1)
        route_logits = torch.where(
            route_valid[..., None], route_logits, torch.zeros_like(route_logits)
        )
        frame_part_weights = route_logits.softmax(dim=-1)
        frame_part_weights = torch.where(
            route_valid[..., None], frame_part_weights, torch.zeros_like(frame_part_weights)
        )
        past_body_centers = torch.einsum(
            "btp,btpc->btc", frame_part_weights, skeleton["part_centers"]
        )
        past_body_route_supported = bounded_interpolation_valid(
            route_valid, self.config.max_root_gap_frames
        )
        past_body_centers = interpolate_missing(past_body_centers, route_valid)
        past_body_centers = torch.where(
            past_body_route_supported[..., None],
            past_body_centers,
            torch.zeros_like(past_body_centers),
        )
        isotropic_part_centers = normalized_xy_to_isotropic(
            skeleton["part_centers"], exo_video.shape[-2:]
        )
        isotropic_body_centers = normalized_xy_to_isotropic(
            past_body_centers, exo_video.shape[-2:]
        )
        body_distance_squared = (
            (isotropic_part_centers - isotropic_body_centers[:, :, None])
            .square()
            .sum(dim=-1)
        )
        body_spread = torch.sqrt(
            (frame_part_weights * body_distance_squared).sum(dim=-1).clamp_min(1e-8)
        )
        body_crop_scales = (self.config.min_crop_fraction + body_spread).clamp(
            max=self.config.crop_fraction
        )
        body_crop_scales = torch.where(
            past_body_route_supported,
            body_crop_scales,
            torch.full_like(body_crop_scales, self.config.crop_fraction),
        )

        observation_pose = tracked_pose[:, -self.config.observation_frames :]
        observation_valid = (
            torch.isfinite(observation_pose[..., :2]).all(dim=-1)
            & torch.isfinite(observation_pose[..., 2])
            & (observation_pose[..., 2] >= self.config.min_pose_confidence)
        )
        observation_times = torch.arange(observation_pose.shape[1], device=observation_pose.device)[
            None, :, None
        ]
        last_valid_index = torch.where(
            observation_valid, observation_times, -torch.ones_like(observation_times)
        ).amax(dim=1)
        last_joint_positions = observation_pose[..., :2].gather(
            1,
            last_valid_index.clamp_min(0)[:, None, :, None].expand(-1, 1, -1, 2),
        )[:, 0]
        last_joint_positions = torch.where(
            (last_valid_index >= 0)[..., None],
            last_joint_positions,
            torch.zeros_like(last_joint_positions),
        )
        future_pose2d = last_joint_positions[:, None] + future_transition["future_pose_offsets"]
        membership = self.skeleton_encoder.membership.to(dtype=future_pose2d.dtype)
        future_part_paths = (
            torch.einsum("pj,bkjc->bkpc", membership, future_pose2d)
            / membership.sum(dim=-1)[None, None, :, None]
        )
        future_path_activity = future_transition["onset_probabilities"][
            :, :, : self.skeleton_encoder.num_parts
        ].cumsum(dim=1)

        scout_indices = scout_frame_indices(
            exo_video.shape[1], self.config.scout_frames, device=exo_video.device
        )
        scene = self._scene_features(exo_video.index_select(1, scout_indices))
        if scene["global"].shape[-1] != self.config.visual_dim:
            raise ValueError("scene encoder output does not match config.visual_dim")
        scene_times = _relative_frame_times(
            scout_indices.to(dtype=exo_video.dtype),
            exo_video.shape[1],
            self.config.fps,
        )
        predicted_view = self.future_predictor(
            skeleton["tokens"],
            skeleton["intention"],
            scene["global"],
            scene_times,
            horizon,
            skeleton["token_valid"],
        )
        object_route = self.object_router(
            predicted_view,
            scene["patches"],
            scene["grid_size"],
            future_part_paths,
            future_path_activity,
            scene_patch_valid,
        )
        object_crop_scales = (self.config.min_crop_fraction + 2 * object_route["spread"]).clamp(
            max=self.config.crop_fraction
        )

        body_tube = self.cropper(exo_video, past_body_centers, body_crop_scales)
        object_tube = self.cropper(exo_video, object_route["centers"], object_crop_scales)
        hand_outputs: dict[str, torch.Tensor] = {}
        if self.config.hand_refinement == "rgb-forecast":
            horizon_feature = self.horizon_embedding(horizon)
            hand_indices = torch.tensor(self.hand_part_indices, device=exo_video.device)
            selector = self.hand_selector(
                skeleton["intention"],
                horizon_feature,
                future_transition["part_activity"].index_select(1, hand_indices),
                future_transition["expected_phase"].index_select(1, hand_indices),
            )
            hand_centers, hand_crop_scales, hand_route_support = self._selected_hand_route(
                tracked_pose,
                selector["hand_selection_st"],
                exo_video.shape[-2:],
            )
            hand_tube = self.hand_cropper(exo_video, hand_centers, hand_crop_scales)
            tubes = torch.stack((body_tube, object_tube, hand_tube), dim=1)
        else:
            tubes = torch.stack((body_tube, object_tube), dim=1)
        batch = exo_video.shape[0]
        tube_features = self.local_video_encoder(tubes.flatten(0, 1)).reshape(
            batch, tubes.shape[1], -1
        )
        if tube_features.shape[-1] != self.config.video_dim:
            raise ValueError("local video encoder output does not match config.video_dim")
        body_features, object_features = tube_features[:, :2].unbind(dim=1)
        routed_semantic_embedding = F.normalize(
            self.routed_semantic_projector(torch.cat((body_features, object_features), dim=-1)),
            dim=-1,
        )
        fused = torch.cat(
            (
                body_features,
                object_features,
                skeleton["intention"],
                self.horizon_embedding(horizon),
            ),
            dim=-1,
        )
        fused_features = self.fusion(fused)
        base_semantic_embedding = F.normalize(self.semantic_projector(fused_features), dim=-1)
        semantic_embedding = base_semantic_embedding
        if self.config.hand_refinement == "rgb-forecast":
            hand_features = tube_features[:, 2]
            wrist_paths = torch.stack((future_pose2d[:, :, 9], future_pose2d[:, :, 10]), dim=1)
            coarse_selected_wrist = torch.einsum(
                "bh,bhkc->bkc", selector["hand_selection_st"], wrist_paths
            )
            hand_future_feature, wrist_residual = self.hand_forecast(
                hand_features,
                object_features,
                skeleton["intention"],
                horizon_feature,
                coarse_selected_wrist,
            )
            refined_wrist = coarse_selected_wrist + wrist_residual
            hoi_feature = self.hoi_refiner(
                hand_future_feature, object_features, body_features, refined_wrist
            )
            gate = torch.sigmoid(self.hand_gate(torch.cat((fused_features, hoi_feature), dim=-1)))
            gate = gate * hand_route_support[:, None].to(gate.dtype)
            refined_fused = fused_features + gate * self.hoi_projection(hoi_feature)
            semantic_embedding = F.normalize(self.semantic_projector(refined_fused), dim=-1)
            hand_semantic_embedding = F.normalize(self.hand_semantic_projector(hoi_feature), dim=-1)
            hand_outputs = {
                **selector,
                "hand_route_valid": hand_route_support > 0,
                "hand_route_support_fraction": hand_route_support,
                "hand_centers": hand_centers,
                "hand_crop_scales": hand_crop_scales,
                "coarse_selected_wrist_path": coarse_selected_wrist,
                "hand_wrist_residual": wrist_residual,
                "refined_active_wrist_path": refined_wrist,
                "hand_future_feature": hand_future_feature,
                "hoi_feature": hoi_feature,
                "hand_gate": gate,
                "base_semantic_embedding": base_semantic_embedding,
                "hand_refined_semantic_embedding": semantic_embedding,
                "hand_semantic_logits": hand_semantic_embedding
                @ self.class_text_embeddings.transpose(0, 1),
            }
        outputs: dict[str, Any] = {
            "class_text_embeddings": self.class_text_embeddings,
            "logits": semantic_embedding @ self.class_text_embeddings.transpose(0, 1),
            "semantic_embedding": semantic_embedding,
            "base_semantic_embedding": base_semantic_embedding,
            "routed_logits": routed_semantic_embedding @ self.class_text_embeddings.transpose(0, 1),
            "routed_semantic_embedding": routed_semantic_embedding,
            "skeleton_logits": skeleton["skeleton_semantic_embedding"]
            @ self.class_text_embeddings.transpose(0, 1),
            "skeleton_semantic_embedding": skeleton["skeleton_semantic_embedding"],
            "predicted_view": predicted_view,
            "future_hazard_logits": future_transition["hazard_logits"],
            "future_onset_probs": future_transition["onset_probabilities"],
            "future_part_activity": future_transition["part_activity"][
                :, : self.skeleton_encoder.num_parts
            ],
            "future_root_activity": future_transition["part_activity"][:, -1],
            "expected_transition_phase": future_transition["expected_phase"],
            "frame_part_weights": frame_part_weights,
            "token_attention": skeleton["token_attention"],
            "token_attention_logits": skeleton["token_attention_logits"],
            "token_scale_ids": skeleton["token_scale_ids"],
            "token_time_centers": skeleton["token_time_centers"],
            "semantic_query": skeleton["semantic_query"],
            "scale_semantics": skeleton["scale_semantics"],
            "scale_valid": skeleton["scale_valid"],
            "token_valid": skeleton["token_valid"],
            "past_body_centers": past_body_centers,
            "past_body_route_valid": route_valid,
            "past_body_route_supported": past_body_route_supported,
            "body_crop_scales": body_crop_scales,
            "future_pose2d": future_pose2d,
            "future_part_paths": future_part_paths,
            "future_path_activity": future_path_activity,
            "object_centers": object_route["centers"],
            "object_crop_scales": object_crop_scales,
            "object_attention": object_route["attention"],
            "object_logits": object_route["logits"],
            "object_grid_size": torch.tensor(
                scene["grid_size"], device=exo_video.device, dtype=torch.long
            ),
            "tube_features": tube_features,
            **hand_outputs,
        }
        if future_ego_video is not None:
            teacher = self._scene_features(safe_future_ego_video)
            sample_valid = future_ego_valid.any(dim=1)
            masked_teacher = torch.where(
                future_ego_valid[..., None],
                teacher["global"],
                torch.zeros_like(teacher["global"]),
            )
            outputs["teacher_view"] = (
                masked_teacher.sum(dim=1) / future_ego_valid.sum(dim=1, keepdim=True).clamp_min(1)
            ).detach()
            outputs["teacher_view_valid"] = sample_valid
        return outputs
