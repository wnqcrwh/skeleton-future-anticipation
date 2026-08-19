from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TemporalSlice:
    name: str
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
        TemporalSlice("short", history_frames=8, slice_frames=2),
        TemporalSlice("medium", history_frames=30, slice_frames=5),
        TemporalSlice("long", history_frames=60, slice_frames=10),
    )


@dataclass(frozen=True)
class SkeletonFutureConfig:
    num_classes: int = 278
    num_joints: int = 17
    pose_channels: int = 3
    fps: int = 15
    skeleton_dim: int = 192
    visual_dim: int = 384
    video_dim: int = 256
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
    patch_size: int = 14
    crop_size: int = 112
    crop_fraction: float = 0.5
    dropout: float = 0.1
    freeze_scene_encoder: bool = True
    slices: tuple[TemporalSlice, ...] = field(default_factory=default_slices)

    def __post_init__(self) -> None:
        if self.pose_channels != 3:
            raise ValueError("pose_channels must be 3 for normalized x, y, confidence")
        if self.skeleton_dim % self.num_heads:
            raise ValueError("skeleton_dim must be divisible by num_heads")
        if self.scout_frames < 2:
            raise ValueError("scout_frames must be at least 2 for trajectory routing")
        if self.future_transition_steps < 2:
            raise ValueError("future_transition_steps must be at least 2")
        if self.transition_prior_weight < 0:
            raise ValueError("transition_prior_weight must be non-negative")
        if not 0 <= self.min_pose_confidence < 1:
            raise ValueError("min_pose_confidence must be in [0, 1)")
        if self.root_smoothing_frames < 1 or self.root_smoothing_frames % 2 == 0:
            raise ValueError("root_smoothing_frames must be a positive odd number")
        if self.max_root_gap_frames < 0:
            raise ValueError("max_root_gap_frames must be non-negative")
        if not 0 < self.crop_fraction <= 1:
            raise ValueError("crop_fraction must be in (0, 1]")

    @property
    def observation_frames(self) -> int:
        return max(spec.history_frames for spec in self.slices)

    @property
    def num_slice_tokens(self) -> int:
        return sum(spec.num_slices for spec in self.slices)
