"""Validated adapter from selected WholeBody133 tracks to the COCO-17 model input."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from .ego_exo4d import SampledPose, observation_pose_quality, timestamp_to_frame
from .spatial import ExoSpatialTransform

WHOLEBODY_NUM_KEYPOINTS = 133
COCO17_SLICE = slice(0, 17)
LEFT_HAND_SLICE = slice(91, 112)
RIGHT_HAND_SLICE = slice(112, 133)
EXTERNAL_POSE_FORMAT_VERSION = 1


def _nearest_frame(frame_ids: Sequence[int], target: int, max_delta: int) -> int | None:
    index = bisect_left(frame_ids, target)
    candidates = frame_ids[max(0, index - 1) : min(len(frame_ids), index + 1)]
    if not candidates:
        return None
    nearest = min(candidates, key=lambda value: (abs(value - target), value))
    return nearest if abs(nearest - target) <= max_delta else None


def load_wholebody_track(
    path: str | Path,
    timestamps: Sequence[float],
    *,
    source_fps: float,
    spatial_transform: ExoSpatialTransform | None = None,
    image_size: tuple[int, int] | None = None,
    min_confidence: float = 0.2,
    max_frame_delta: int = 1,
) -> SampledPose:
    """Load one already-selected causal track from a pickle-free NPZ artifact."""

    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("source_fps must be finite and positive")
    if not math.isfinite(min_confidence) or not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be in [0,1]")
    if max_frame_delta < 0:
        raise ValueError("max_frame_delta must be non-negative")
    if image_size is None or len(image_size) != 2 or min(image_size) < 2:
        raise ValueError("decoded image_size is required")

    with np.load(Path(path), allow_pickle=False) as artifact:
        if set(artifact.files) != {
            "format_version",
            "frame_ids",
            "source_fps",
            "image_size",
            "keypoints",
            "scores",
        }:
            raise ValueError("external pose artifact fields are invalid")
        version = np.asarray(artifact["format_version"])
        frame_ids = np.asarray(artifact["frame_ids"])
        artifact_fps = np.asarray(artifact["source_fps"])
        artifact_image_size = np.asarray(artifact["image_size"])
        keypoints = np.asarray(artifact["keypoints"])
        scores = np.asarray(artifact["scores"])
    if version.shape != () or int(version) != EXTERNAL_POSE_FORMAT_VERSION:
        raise ValueError("external pose artifact version is unsupported")
    if frame_ids.ndim != 1 or not np.issubdtype(frame_ids.dtype, np.integer):
        raise ValueError("external pose frame_ids must be an integer vector")
    if (
        artifact_fps.shape != ()
        or not np.isfinite(artifact_fps)
        or not math.isclose(float(artifact_fps), source_fps, rel_tol=0, abs_tol=1e-6)
    ):
        raise ValueError("external pose source_fps does not match the dataset")
    if artifact_image_size.shape != (2,) or tuple(artifact_image_size.tolist()) != image_size:
        raise ValueError("external pose image_size does not match decoded RGB")
    if frame_ids.size == 0 or np.any(frame_ids < 0) or np.any(frame_ids[1:] <= frame_ids[:-1]):
        raise ValueError("external pose frame_ids must be non-empty and strictly increasing")
    expected_keypoints = (frame_ids.size, WHOLEBODY_NUM_KEYPOINTS, 2)
    expected_scores = (frame_ids.size, WHOLEBODY_NUM_KEYPOINTS)
    if keypoints.shape != expected_keypoints or scores.shape != expected_scores:
        raise ValueError("external pose arrays do not match WholeBody133")
    if not np.issubdtype(keypoints.dtype, np.floating) or not np.issubdtype(
        scores.dtype, np.floating
    ):
        raise ValueError("external pose keypoints and scores must be floating arrays")
    if not np.isfinite(keypoints).all() or not np.isfinite(scores).all():
        raise ValueError("external pose arrays must be finite")
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("external pose scores must be in [0,1]")

    frame_list = [int(value) for value in frame_ids]
    row_by_frame = {frame: index for index, frame in enumerate(frame_list)}
    matched = tuple(
        _nearest_frame(frame_list, timestamp_to_frame(time, source_fps), max_frame_delta)
        for time in timestamps
    )
    values = torch.zeros(len(timestamps), 17, 3, dtype=torch.float32)
    valid = torch.zeros(len(timestamps), 17, dtype=torch.bool)
    for time_index, frame_id in enumerate(matched):
        if frame_id is None:
            continue
        source_index = row_by_frame[frame_id]
        points = torch.from_numpy(keypoints[source_index, COCO17_SLICE]).to(torch.float32)
        confidence = torch.from_numpy(scores[source_index, COCO17_SLICE]).to(torch.float32)
        normalized = (
            spatial_transform.normalize_source_points(points, image_size)
            if spatial_transform is not None
            else _normalize_image_points(points, image_size)
        )
        joint_valid = (confidence >= min_confidence) & (normalized.abs() <= 1).all(dim=-1)
        values[time_index, :, :2] = torch.where(
            joint_valid[:, None], normalized, torch.zeros_like(normalized)
        )
        values[time_index, :, 2] = torch.where(
            joint_valid, confidence, torch.zeros_like(confidence)
        )
        valid[time_index] = joint_valid
    return SampledPose(values=values, valid=valid, source_frames=matched)


def _normalize_image_points(
    points: torch.Tensor, image_size: tuple[int, int] | None
) -> torch.Tensor:
    if image_size is None:
        raise ValueError("image_size is required")
    height, width = image_size
    scale = points.new_tensor((width - 1, height - 1))
    return 2 * points / scale - 1


def external_pose_quality(pose: SampledPose) -> dict[str, float]:
    """Add confidence, maximum gap, and normalized jitter to the shared pose audit."""

    metrics = observation_pose_quality(pose)
    frame_valid = pose.valid.any(dim=-1)
    gaps: list[int] = []
    current = 0
    for present in frame_valid.tolist():
        current = 0 if present else current + 1
        gaps.append(current)
    confidence = pose.values[..., 2][pose.valid]
    metrics["median_confidence"] = float(confidence.median()) if confidence.numel() else 0.0
    metrics["max_missing_frame_gap"] = float(max(gaps, default=0))

    pair_valid = pose.valid[1:] & pose.valid[:-1]
    displacement = (pose.values[1:, :, :2] - pose.values[:-1, :, :2]).norm(dim=-1)
    root_scales = []
    for left, right in ((5, 6), (11, 12)):
        usable = pose.valid[:, left] & pose.valid[:, right]
        if usable.any():
            root_scales.append(
                (pose.values[usable, left, :2] - pose.values[usable, right, :2]).norm(dim=-1)
            )
    scale = torch.cat(root_scales).median() if root_scales else torch.tensor(0.0)
    usable_motion = displacement[pair_valid]
    metrics["normalized_median_jitter"] = (
        float(usable_motion.median() / scale)
        if usable_motion.numel() and float(scale) > 1e-6
        else math.inf
    )
    return metrics


def external_pose_passes(
    pose: SampledPose,
    *,
    min_frame_coverage: float = 0.75,
    min_joint_coverage: float = 0.5,
    min_root_coverage: float = 0.5,
    min_median_confidence: float = 0.3,
    max_missing_frame_gap: int = 6,
) -> bool:
    """Apply frozen hard eligibility rules; jitter remains a soft ranking metric."""

    if max_missing_frame_gap < 0:
        raise ValueError("max_missing_frame_gap must be non-negative")
    thresholds = (
        min_frame_coverage,
        min_joint_coverage,
        min_root_coverage,
        min_median_confidence,
    )
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in thresholds):
        raise ValueError("external pose coverage thresholds must be in [0,1]")
    metrics = external_pose_quality(pose)
    return (
        metrics["frame_any_joint_coverage"] >= min_frame_coverage
        and metrics["overall_joint_coverage"] >= min_joint_coverage
        and metrics["root_support_coverage"] >= min_root_coverage
        and metrics["median_confidence"] >= min_median_confidence
        and metrics["max_missing_frame_gap"] <= max_missing_frame_gap
    )
