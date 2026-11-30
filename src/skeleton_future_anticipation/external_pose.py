"""Validated adapter from selected WholeBody133 tracks to the causal model input."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from .ego_exo4d import SampledPose, timestamp_to_frame
from .parts import (
    WHOLEBODY133_LEFT_HAND,
    WHOLEBODY133_NUM_JOINTS,
    WHOLEBODY133_RIGHT_HAND,
    WHOLEBODY133_ROUTING_JOINTS,
)
from .spatial import ExoSpatialTransform

WHOLEBODY_NUM_KEYPOINTS = WHOLEBODY133_NUM_JOINTS
LEFT_HAND_SLICE = WHOLEBODY133_LEFT_HAND
RIGHT_HAND_SLICE = WHOLEBODY133_RIGHT_HAND
EXTERNAL_POSE_FORMAT_VERSION = 2
BODY_BONE_EDGES = np.asarray(
    (
        (5, 7),
        (7, 9),
        (6, 8),
        (8, 10),
        (5, 6),
        (5, 11),
        (6, 12),
        (11, 12),
        (11, 13),
        (13, 15),
        (12, 14),
        (14, 16),
    ),
    dtype=np.int64,
)
MAX_BODY_BONE_BOX_DIAGONAL_RATIO = 0.65
MAX_OVERSIZED_BODY_BONES_PER_FRAME = 1


def body_geometry_frame_valid(
    keypoints: np.ndarray,
    scores: np.ndarray,
    bboxes: np.ndarray,
    *,
    min_confidence: float = 0.2,
) -> np.ndarray:
    """Reject frames with multiple high-confidence, anatomically impossible body bones."""

    box_diagonal = np.linalg.norm(bboxes[:, 2:] - bboxes[:, :2], axis=-1)
    left, right = BODY_BONE_EDGES.T
    lengths = np.linalg.norm(keypoints[:, left] - keypoints[:, right], axis=-1)
    visible = (scores[:, left] >= min_confidence) & (scores[:, right] >= min_confidence)
    oversized = visible & (lengths > MAX_BODY_BONE_BOX_DIAGONAL_RATIO * box_diagonal[:, None])
    return (box_diagonal > 0) & (oversized.sum(axis=-1) <= MAX_OVERSIZED_BODY_BONES_PER_FRAME)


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
            "bboxes",
            "bbox_scores",
            "link_scores",
        }:
            raise ValueError("external pose artifact fields are invalid")
        version = np.asarray(artifact["format_version"])
        frame_ids = np.asarray(artifact["frame_ids"])
        artifact_fps = np.asarray(artifact["source_fps"])
        artifact_image_size = np.asarray(artifact["image_size"])
        keypoints = np.asarray(artifact["keypoints"])
        scores = np.asarray(artifact["scores"])
        bboxes = np.asarray(artifact["bboxes"])
        bbox_scores = np.asarray(artifact["bbox_scores"])
        link_scores = np.asarray(artifact["link_scores"])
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
    if bboxes.shape != (frame_ids.size, 4) or bbox_scores.shape != (frame_ids.size,):
        raise ValueError("external pose boxes do not match the frame axis")
    if link_scores.shape != (frame_ids.size,):
        raise ValueError("external pose identity scores do not match the frame axis")
    if not np.issubdtype(keypoints.dtype, np.floating) or not np.issubdtype(
        scores.dtype, np.floating
    ):
        raise ValueError("external pose keypoints and scores must be floating arrays")
    if not all(
        np.isfinite(value).all() for value in (keypoints, scores, bboxes, bbox_scores, link_scores)
    ):
        raise ValueError("external pose arrays must be finite")
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("external pose scores must be in [0,1]")
    if np.any((bbox_scores < 0) | (bbox_scores > 1)) or np.any(
        (link_scores < 0) | (link_scores > 1)
    ):
        raise ValueError("external pose tracking scores must be in [0,1]")

    frame_list = [int(value) for value in frame_ids]
    row_by_frame = {frame: index for index, frame in enumerate(frame_list)}
    matched = tuple(
        _nearest_frame(frame_list, timestamp_to_frame(time, source_fps), max_frame_delta)
        for time in timestamps
    )
    values = torch.zeros(len(timestamps), WHOLEBODY_NUM_KEYPOINTS, 3, dtype=torch.float32)
    valid = torch.zeros(len(timestamps), WHOLEBODY_NUM_KEYPOINTS, dtype=torch.bool)
    geometry_valid = body_geometry_frame_valid(
        keypoints,
        scores,
        bboxes,
        min_confidence=min_confidence,
    )
    for time_index, frame_id in enumerate(matched):
        if frame_id is None:
            continue
        source_index = row_by_frame[frame_id]
        points = torch.from_numpy(keypoints[source_index]).to(torch.float32)
        confidence = torch.from_numpy(scores[source_index]).to(torch.float32)
        normalized = (
            spatial_transform.normalize_source_points(points, image_size)
            if spatial_transform is not None
            else _normalize_image_points(points, image_size)
        )
        joint_valid = (
            (confidence >= min_confidence)
            & (normalized.abs() <= 1).all(dim=-1)
            & bool(geometry_valid[source_index])
        )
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

    if pose.values.ndim != 3 or pose.values.shape[1:] != (WHOLEBODY_NUM_KEYPOINTS, 3):
        raise ValueError("external pose values must have shape [T,133,3]")
    if pose.valid.shape != pose.values.shape[:2] or pose.valid.dtype != torch.bool:
        raise ValueError("external pose validity must be boolean [T,133]")
    routing_indices = torch.as_tensor(
        WHOLEBODY133_ROUTING_JOINTS,
        device=pose.valid.device,
    )
    routing_valid = pose.valid.index_select(1, routing_indices)
    routing_values = pose.values.index_select(1, routing_indices)
    any_routing_joint_valid = routing_valid.any(dim=-1)
    reliable_body_frame = (pose.valid[:, 5] & pose.valid[:, 6]) | (
        pose.valid[:, 11] & pose.valid[:, 12]
    )
    root_valid = pose.valid[:, (5, 6, 11, 12)].sum(dim=-1) >= 2
    left_hand_valid = pose.valid[:, LEFT_HAND_SLICE].float().mean(dim=-1)
    right_hand_valid = pose.valid[:, RIGHT_HAND_SLICE].float().mean(dim=-1)
    metrics = {
        "frame_any_joint_coverage": float(any_routing_joint_valid.float().mean()),
        "reliable_body_frame_coverage": float(reliable_body_frame.float().mean()),
        "overall_joint_coverage": float(routing_valid.float().mean()),
        "root_support_coverage": float(root_valid.float().mean()),
        "left_hand_joint_coverage": float(left_hand_valid.mean()),
        "right_hand_joint_coverage": float(right_hand_valid.mean()),
    }
    gaps: list[int] = []
    current = 0
    for present in reliable_body_frame.tolist():
        current = 0 if present else current + 1
        gaps.append(current)
    confidence = routing_values[..., 2][routing_valid]
    metrics["median_confidence"] = float(confidence.median()) if confidence.numel() else 0.0
    metrics["max_missing_frame_gap"] = float(max(gaps, default=0))

    pair_valid = routing_valid[1:] & routing_valid[:-1]
    displacement = (routing_values[1:, :, :2] - routing_values[:-1, :, :2]).norm(dim=-1)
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
    min_active_hand_coverage: float = 0.1,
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
        min_active_hand_coverage,
    )
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in thresholds):
        raise ValueError("external pose coverage thresholds must be in [0,1]")
    metrics = external_pose_quality(pose)
    active_hand_coverage = max(
        metrics["left_hand_joint_coverage"], metrics["right_hand_joint_coverage"]
    )
    return (
        metrics["reliable_body_frame_coverage"] >= min_frame_coverage
        and metrics["overall_joint_coverage"] >= min_joint_coverage
        and metrics["root_support_coverage"] >= min_root_coverage
        and metrics["median_confidence"] >= min_median_confidence
        and active_hand_coverage >= min_active_hand_coverage
        and metrics["max_missing_frame_gap"] <= max_missing_frame_gap
    )
