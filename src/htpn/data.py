from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class SampleIndex:
    sequence: int
    observation_end: int
    horizon_frames: int


class SkeletonAnticipationDataset(Dataset[dict[str, torch.Tensor]]):
    """Sliding-window samples from frame-labelled skeleton sequences."""

    def __init__(
        self,
        sequences: list[np.ndarray],
        labels: list[np.ndarray],
        *,
        observation_frames: int,
        horizons_seconds: tuple[float, ...],
        fps: int,
        stride: int = 1,
    ) -> None:
        if len(sequences) != len(labels):
            raise ValueError("sequences and labels must contain the same number of items")
        if not horizons_seconds:
            raise ValueError("At least one prediction horizon is required")
        self.sequences = sequences
        self.labels = labels
        self.observation_frames = observation_frames
        self.fps = fps
        self.indices: list[SampleIndex] = []

        horizon_frames = tuple(max(1, round(value * fps)) for value in horizons_seconds)
        for sequence_index, (sequence, frame_labels) in enumerate(zip(sequences, labels)):
            if len(sequence) != len(frame_labels):
                raise ValueError(f"Sequence {sequence_index} and its labels have different lengths")
            for end in range(observation_frames - 1, len(sequence), stride):
                for future in horizon_frames:
                    if end + future < len(sequence):
                        self.indices.append(SampleIndex(sequence_index, end, future))

    @classmethod
    def from_npz(
        cls,
        path: str | Path,
        *,
        observation_frames: int,
        horizons_seconds: tuple[float, ...],
        fps: int,
        stride: int = 1,
    ) -> "SkeletonAnticipationDataset":
        archive = np.load(path, allow_pickle=True)
        sequences = [np.asarray(item, dtype=np.float32) for item in archive["sequences"]]
        labels = [np.asarray(item, dtype=np.int64) for item in archive["labels"]]
        return cls(
            sequences,
            labels,
            observation_frames=observation_frames,
            horizons_seconds=horizons_seconds,
            fps=fps,
            stride=stride,
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.indices[index]
        start = sample.observation_end - self.observation_frames + 1
        sequence = self.sequences[sample.sequence]
        labels = self.labels[sample.sequence]
        return {
            "skeleton": torch.from_numpy(sequence[start : sample.observation_end + 1]),
            "history_labels": torch.from_numpy(labels[start : sample.observation_end + 1]),
            "horizon": torch.tensor(sample.horizon_frames / self.fps, dtype=torch.float32),
            "target": torch.tensor(
                labels[sample.observation_end + sample.horizon_frames], dtype=torch.long
            ),
        }


def synthetic_sequences(
    *, num_sequences: int, frames: int, joints: int, classes: int, seed: int = 0
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Create deterministic moving skeletons for smoke tests, not research experiments."""

    generator = np.random.default_rng(seed)
    sequences: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for _ in range(num_sequences):
        increments = generator.normal(0.0, 0.02, size=(frames, joints, 3)).astype(np.float32)
        sequences.append(np.cumsum(increments, axis=0))
        segment = max(frames // classes, 1)
        labels.append(np.minimum(np.arange(frames) // segment, classes - 1).astype(np.int64))
    return sequences, labels

