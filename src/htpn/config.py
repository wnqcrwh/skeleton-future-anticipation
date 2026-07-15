from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TemporalScale:
    """A temporal slicing scale expressed in frames."""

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


def default_scales(fps: int = 30) -> tuple[TemporalScale, ...]:
    """Recent, intermediate, and long-term slicing branches.

    At the default 30 FPS, the short branch uses exact 0.2-second slices because
    0.25 seconds would contain a non-integral 7.5 frames.
    """

    if fps % 10 or fps % 2:
        raise ValueError("The default scales require fps to be divisible by ten")
    return (
        TemporalScale("short", fps, fps // 5),
        TemporalScale("medium", 2 * fps, fps // 2),
        TemporalScale("long", 4 * fps, fps),
    )


@dataclass
class HTPNConfig:
    num_joints: int = 25
    in_channels: int = 3
    num_classes: int = 51
    fps: int = 30
    dim: int = 128
    num_heads: int = 4
    num_layers: int = 3
    mlp_ratio: int = 4
    dropout: float = 0.1
    root_joint: int = 0
    scales: tuple[TemporalScale, ...] = field(default_factory=default_scales)

    @property
    def observation_frames(self) -> int:
        return max(scale.history_frames for scale in self.scales)
