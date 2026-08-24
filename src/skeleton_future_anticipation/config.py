from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class TemporalSlice:
    history_frames: int
    slice_frames: int

    def __post_init__(self) -> None:
        if self.history_frames <= 0 or self.slice_frames <= 0:
            raise ValueError("history_frames and slice_frames must be positive")
        if self.history_frames % self.slice_frames:
            raise ValueError("history_frames must be divisible by slice_frames")

    @property
    def num_slices(self) -> int:
        return self.history_frames // self.slice_frames


def default_slices() -> tuple[TemporalSlice, ...]:
    return (
        TemporalSlice(history_frames=8, slice_frames=2),
        TemporalSlice(history_frames=30, slice_frames=5),
        TemporalSlice(history_frames=60, slice_frames=10),
    )


@dataclass(frozen=True)
class SkeletonFutureConfig:
    num_classes: int
    num_joints: int = 17
    pose_channels: int = 3
    fps: int = 15
    skeleton_dim: int = 192
    visual_dim: int = 384
    video_dim: int = 256
    semantic_dim: int = 768
    num_heads: int = 6
    skeleton_layers: int = 6
    future_layers: int = 2
    future_transition_steps: int = 15
    transition_prior_weight: float = 0.5
    min_pose_confidence: float = 0.2
    root_smoothing_frames: int = 3
    max_root_gap_frames: int = 3
    mlp_ratio: int = 4
    scout_frames: int = 4
    object_prior_sigma: float = 0.5
    crop_size: int = 112
    min_crop_fraction: float = 0.15
    crop_fraction: float = 0.5
    hand_refinement: str = "none"
    hand_crop_fraction: float = 0.25
    hand_min_crop_fraction: float = 0.1
    dropout: float = 0.1
    freeze_scene_encoder: bool = True
    slices: tuple[TemporalSlice, ...] = field(default_factory=default_slices)

    def __post_init__(self) -> None:
        if self.num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if self.num_joints != 17:
            raise ValueError("num_joints must be 17 for the COCO-17 skeleton layout")
        if self.pose_channels != 3:
            raise ValueError("pose_channels must be 3 for normalized x, y, confidence")
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        if min(self.skeleton_dim, self.visual_dim, self.video_dim, self.semantic_dim) <= 0:
            raise ValueError("model dimensions must be positive")
        if self.num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if self.skeleton_dim % 2:
            raise ValueError("skeleton_dim must be even for continuous-time embeddings")
        if self.skeleton_dim % self.num_heads:
            raise ValueError("skeleton_dim must be divisible by num_heads")
        if self.skeleton_layers < 1 or self.future_layers < 1:
            raise ValueError("skeleton_layers and future_layers must be positive")
        if self.mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive")
        if self.scout_frames < 2:
            raise ValueError("scout_frames must be at least 2 for trajectory routing")
        if not math.isfinite(self.object_prior_sigma) or self.object_prior_sigma <= 0:
            raise ValueError("object_prior_sigma must be positive")
        if self.future_transition_steps < 2:
            raise ValueError("future_transition_steps must be at least 2")
        if not math.isfinite(self.transition_prior_weight) or self.transition_prior_weight < 0:
            raise ValueError("transition_prior_weight must be non-negative")
        if not math.isfinite(self.min_pose_confidence) or not 0 <= self.min_pose_confidence < 1:
            raise ValueError("min_pose_confidence must be in [0, 1)")
        if self.root_smoothing_frames < 1 or self.root_smoothing_frames % 2 == 0:
            raise ValueError("root_smoothing_frames must be a positive odd number")
        if self.max_root_gap_frames < 0:
            raise ValueError("max_root_gap_frames must be non-negative")
        if self.crop_size < 1:
            raise ValueError("crop_size must be positive")
        crop_fractions = (self.min_crop_fraction, self.crop_fraction)
        if not all(math.isfinite(value) for value in crop_fractions) or not (
            0 < self.min_crop_fraction <= self.crop_fraction <= 1
        ):
            raise ValueError("crop fractions must satisfy 0 < min <= max <= 1")
        if self.hand_refinement not in {"none", "rgb-forecast"}:
            raise ValueError("hand_refinement must be 'none' or 'rgb-forecast'")
        hand_crop_fractions = (self.hand_min_crop_fraction, self.hand_crop_fraction)
        if not all(math.isfinite(value) for value in hand_crop_fractions) or not (
            0 < self.hand_min_crop_fraction <= self.hand_crop_fraction <= 1
        ):
            raise ValueError("hand crop fractions must satisfy 0 < min <= max <= 1")
        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if not self.slices:
            raise ValueError("slices must contain at least one temporal scale")

    @property
    def observation_frames(self) -> int:
        return max(spec.history_frames for spec in self.slices)
