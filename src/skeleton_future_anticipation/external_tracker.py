"""Identity-consistent RTMW candidate selection and WholeBody133 artifact QC."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .ego_exo4d import SampledPose, file_sha256
from .external_pose import (
    EXTERNAL_POSE_FORMAT_VERSION,
    body_geometry_frame_valid,
    external_pose_passes,
    external_pose_quality,
)
from .parts import WHOLEBODY133_NUM_JOINTS


@dataclass(frozen=True)
class PoseCandidates:
    keypoints: np.ndarray
    scores: np.ndarray
    bboxes: np.ndarray
    bbox_scores: np.ndarray

    def __post_init__(self) -> None:
        count = self.keypoints.shape[0] if self.keypoints.ndim == 3 else -1
        if self.keypoints.shape != (count, WHOLEBODY133_NUM_JOINTS, 2):
            raise ValueError("candidate keypoints must have shape [N,133,2]")
        if self.scores.shape != (count, WHOLEBODY133_NUM_JOINTS):
            raise ValueError("candidate scores must have shape [N,133]")
        if self.bboxes.shape != (count, 4) or self.bbox_scores.shape != (count,):
            raise ValueError("candidate boxes must have shapes [N,4] and [N]")
        arrays = (self.keypoints, self.scores, self.bboxes, self.bbox_scores)
        if any(not np.issubdtype(value.dtype, np.floating) for value in arrays):
            raise ValueError("candidate arrays must be floating point")
        if any(not np.isfinite(value).all() for value in arrays):
            raise ValueError("candidate arrays must be finite")
        if np.any((self.scores < 0) | (self.scores > 1)) or np.any(
            (self.bbox_scores < 0) | (self.bbox_scores > 1)
        ):
            raise ValueError("candidate confidence values must be in [0,1]")
        if np.any(self.bboxes[:, 2:] <= self.bboxes[:, :2]):
            raise ValueError("candidate boxes must have positive area")


@dataclass(frozen=True)
class SelectedTrack:
    selected_indices: np.ndarray
    link_scores: np.ndarray
    keypoints: np.ndarray
    scores: np.ndarray
    bboxes: np.ndarray
    bbox_scores: np.ndarray


def simcc_visibility_scores(
    simcc_x: np.ndarray,
    simcc_y: np.ndarray,
    *,
    sigma: tuple[float, float],
    decode_beta: float = 150.0,
) -> np.ndarray:
    """Decode normalized visibility using the MMPose SimCCLabel rule."""

    if (
        simcc_x.ndim != 3
        or simcc_y.ndim != 3
        or simcc_x.shape[:2] != simcc_y.shape[:2]
        or min(simcc_x.shape[-1], simcc_y.shape[-1]) < 1
    ):
        raise ValueError("SimCC axes must have aligned shapes [N,133,L]")
    if simcc_x.shape[1] != WHOLEBODY133_NUM_JOINTS:
        raise ValueError("SimCC outputs must contain 133 keypoints")
    if not np.isfinite(simcc_x).all() or not np.isfinite(simcc_y).all():
        raise ValueError("SimCC outputs must be finite")
    if (
        len(sigma) != 2
        or any(not math.isfinite(value) or value <= 0 for value in sigma)
        or not math.isfinite(decode_beta)
        or decode_beta <= 0
    ):
        raise ValueError("SimCC visibility parameters must be positive")

    def maximum_softmax_probability(values: np.ndarray, scale: float) -> np.ndarray:
        shifted = (values - values.max(axis=-1, keepdims=True)) * scale
        return 1.0 / np.exp(shifted).sum(axis=-1)

    x_score = maximum_softmax_probability(simcc_x, decode_beta * sigma[0])
    y_score = maximum_softmax_probability(simcc_y, decode_beta * sigma[1])
    return (0.5 * (x_score + y_score)).astype(np.float32, copy=False)


def boxes_from_keypoints(
    keypoints: np.ndarray,
    scores: np.ndarray,
    image_size: tuple[int, int],
    *,
    confidence_threshold: float = 0.2,
    padding_fraction: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive stable person boxes when the inference wrapper returns only landmarks."""

    if keypoints.ndim != 3 or keypoints.shape[1:] != (WHOLEBODY133_NUM_JOINTS, 2):
        raise ValueError("keypoints must have shape [N,133,2]")
    if scores.shape != keypoints.shape[:2]:
        raise ValueError("scores must have shape [N,133]")
    height, width = image_size
    if min(height, width) < 2:
        raise ValueError("image_size must be positive")
    boxes = np.zeros((keypoints.shape[0], 4), dtype=np.float32)
    confidence = np.zeros(keypoints.shape[0], dtype=np.float32)
    for index in range(keypoints.shape[0]):
        body_valid = scores[index, :17] >= confidence_threshold
        if body_valid.sum() >= 3:
            points = keypoints[index, :17][body_valid]
            point_scores = scores[index, :17][body_valid]
        else:
            wholebody_valid = scores[index] >= confidence_threshold
            if wholebody_valid.sum() < 3:
                continue
            points = keypoints[index][wholebody_valid]
            point_scores = scores[index][wholebody_valid]
        if points.shape[0] < 3:
            continue
        minimum = points.min(axis=0)
        maximum = points.max(axis=0)
        padding = np.maximum(maximum - minimum, 1) * padding_fraction
        boxes[index, :2] = np.maximum(minimum - padding, 0)
        boxes[index, 2:] = np.minimum(maximum + padding, (width - 1, height - 1))
        confidence[index] = float(np.median(point_scores))
    return boxes, confidence


def _box_iou(left: np.ndarray, right: np.ndarray) -> float:
    intersection_min = np.maximum(left[:2], right[:2])
    intersection_max = np.minimum(left[2:], right[2:])
    intersection = np.maximum(intersection_max - intersection_min, 0)
    intersection_area = float(intersection.prod())
    left_area = float(np.maximum(left[2:] - left[:2], 0).prod())
    right_area = float(np.maximum(right[2:] - right[:2], 0).prod())
    return intersection_area / max(left_area + right_area - intersection_area, 1e-6)


def candidate_identity_metrics(
    left: PoseCandidates, left_index: int, right: PoseCandidates, right_index: int
) -> tuple[float, float]:
    """Return bbox IoU and bbox-normalized body-joint displacement."""

    iou = _box_iou(left.bboxes[left_index], right.bboxes[right_index])
    valid = (left.scores[left_index, :17] >= 0.2) & (right.scores[right_index, :17] >= 0.2)
    if valid.sum() < 3:
        return iou, math.inf
    displacement = np.linalg.norm(
        left.keypoints[left_index, :17][valid] - right.keypoints[right_index, :17][valid],
        axis=-1,
    )
    diagonal = np.linalg.norm(right.bboxes[right_index, 2:] - right.bboxes[right_index, :2])
    return iou, float(np.median(displacement)) / max(float(diagonal), 1)


def _identity_similarity(
    left: PoseCandidates, left_index: int, right: PoseCandidates, right_index: int
) -> float:
    iou, normalized_displacement = candidate_identity_metrics(left, left_index, right, right_index)
    pose_similarity = (
        0.0
        if not math.isfinite(normalized_displacement)
        else math.exp(-4 * normalized_displacement)
    )
    return 0.55 * iou + 0.45 * pose_similarity


def _emission(candidate: PoseCandidates, image_size: tuple[int, int]) -> np.ndarray:
    height, width = image_size
    boxes = candidate.bboxes
    area_fraction = (
        np.maximum(boxes[:, 2] - boxes[:, 0], 0)
        * np.maximum(boxes[:, 3] - boxes[:, 1], 0)
        / (height * width)
    )
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    image_center = np.asarray((width / 2, height / 2), dtype=np.float32)
    centrality = np.exp(
        -np.linalg.norm((centers - image_center) / np.asarray((width, height)), axis=-1) * 2
    )
    pose_confidence = np.median(candidate.scores[:, :17], axis=-1)
    return (
        0.45 * pose_confidence
        + 0.3 * candidate.bbox_scores
        + 0.15 * np.sqrt(area_fraction.clip(min=0))
        + 0.1 * centrality
    )


def select_primary_track(
    frame_ids: Sequence[int],
    candidates: Sequence[PoseCandidates],
    image_size: tuple[int, int],
    *,
    max_link_gap: int = 3,
    anchors: Mapping[int, PoseCandidates] | None = None,
    min_anchor_similarity: float = 0.7,
    require_anchor_per_segment: bool = False,
) -> SelectedTrack:
    """Use segment-wise dynamic programming to avoid per-frame identity switching."""

    if len(frame_ids) != len(candidates) or not frame_ids:
        raise ValueError("frame_ids and candidates must be non-empty and aligned")
    frame_ids_array = np.asarray(frame_ids, dtype=np.int64)
    if np.any(frame_ids_array < 0) or np.any(frame_ids_array[1:] <= frame_ids_array[:-1]):
        raise ValueError("frame_ids must be strictly increasing non-negative integers")
    if max_link_gap < 0:
        raise ValueError("max_link_gap must be non-negative")
    if not math.isfinite(min_anchor_similarity) or not 0 <= min_anchor_similarity <= 1:
        raise ValueError("min_anchor_similarity must be in [0,1]")
    anchors = {} if anchors is None else dict(anchors)
    frame_id_set = {int(value) for value in frame_ids_array}
    if not set(anchors) <= frame_id_set:
        raise ValueError("anchor frames must be present in the tracked frame axis")
    if any(anchor.keypoints.shape[0] != 1 for anchor in anchors.values()):
        raise ValueError("every anchor frame must contain exactly one frozen identity")

    selected = np.full(len(candidates), -1, dtype=np.int64)
    links = np.zeros(len(candidates), dtype=np.float32)
    nonempty = [index for index, item in enumerate(candidates) if item.keypoints.shape[0]]
    segment: list[int] = []

    def solve(indices: list[int]) -> None:
        if not indices:
            return
        if require_anchor_per_segment and not any(
            int(frame_ids_array[index]) in anchors for index in indices
        ):
            raise ValueError("every independently linked segment requires an identity anchor")

        def anchored_emission(index: int) -> np.ndarray:
            emission = _emission(candidates[index], image_size)
            anchor = anchors.get(int(frame_ids_array[index]))
            if anchor is None:
                return emission
            similarities = np.asarray(
                [
                    _identity_similarity(anchor, 0, candidates[index], candidate_index)
                    for candidate_index in range(candidates[index].keypoints.shape[0])
                ],
                dtype=np.float64,
            )
            if similarities.size == 0 or float(similarities.max()) < min_anchor_similarity:
                raise ValueError(
                    f"no RTMW candidate matches the frozen identity at frame "
                    f"{int(frame_ids_array[index])}"
                )
            selected_anchor = int(similarities.argmax())
            constrained = np.full(emission.shape, -np.inf, dtype=np.float64)
            constrained[selected_anchor] = emission[selected_anchor]
            return constrained

        scores = anchored_emission(indices[0])
        backpointers: list[np.ndarray] = []
        for previous_frame, current_frame in pairwise(indices):
            previous = candidates[previous_frame]
            current = candidates[current_frame]
            transition = np.empty((previous.keypoints.shape[0], current.keypoints.shape[0]))
            for left in range(previous.keypoints.shape[0]):
                for right in range(current.keypoints.shape[0]):
                    transition[left, right] = _identity_similarity(previous, left, current, right)
            combined = scores[:, None] + 1.5 * transition
            pointer = combined.argmax(axis=0)
            scores = anchored_emission(current_frame) + combined[pointer, np.arange(pointer.size)]
            backpointers.append(pointer)
        state = int(scores.argmax())
        selected[indices[-1]] = state
        for pointer, frame in zip(reversed(backpointers), reversed(indices[:-1])):
            state = int(pointer[state])
            selected[frame] = state
        for previous_frame, current_frame in pairwise(indices):
            left = int(selected[previous_frame])
            right = int(selected[current_frame])
            links[current_frame] = _identity_similarity(
                candidates[previous_frame], left, candidates[current_frame], right
            )

    for frame in nonempty:
        if segment and frame_ids_array[frame] - frame_ids_array[segment[-1]] > max_link_gap + 1:
            solve(segment)
            segment = []
        segment.append(frame)
    solve(segment)

    keypoints = np.zeros((len(candidates), WHOLEBODY133_NUM_JOINTS, 2), dtype=np.float32)
    scores = np.zeros((len(candidates), WHOLEBODY133_NUM_JOINTS), dtype=np.float32)
    bboxes = np.zeros((len(candidates), 4), dtype=np.float32)
    bbox_scores = np.zeros(len(candidates), dtype=np.float32)
    for frame, candidate_index in enumerate(selected):
        if candidate_index < 0:
            continue
        item = candidates[frame]
        keypoints[frame] = item.keypoints[candidate_index]
        scores[frame] = item.scores[candidate_index]
        bboxes[frame] = item.bboxes[candidate_index]
        bbox_scores[frame] = item.bbox_scores[candidate_index]
    return SelectedTrack(selected, links, keypoints, scores, bboxes, bbox_scores)


def track_quality(
    track: SelectedTrack,
    *,
    min_confidence: float = 0.2,
) -> dict[str, float]:
    valid = track.scores >= min_confidence
    valid &= body_geometry_frame_valid(
        track.keypoints,
        track.scores,
        track.bboxes,
        min_confidence=min_confidence,
    )[:, None]
    values = torch.from_numpy(np.concatenate((track.keypoints, track.scores[..., None]), axis=-1))
    pose = SampledPose(
        values=values,
        valid=torch.from_numpy(valid),
        source_frames=tuple(range(track.scores.shape[0])),
    )
    metrics = external_pose_quality(pose)
    linked = track.link_scores[track.link_scores > 0]
    metrics["identity_median_link_score"] = float(np.median(linked)) if linked.size else 0.0
    metrics["detected_frame_fraction"] = float((track.selected_indices >= 0).mean())
    metrics["active_hand_joint_coverage"] = max(
        metrics["left_hand_joint_coverage"], metrics["right_hand_joint_coverage"]
    )
    return metrics


def track_passes(
    track: SelectedTrack,
    *,
    min_active_hand_coverage: float = 0.1,
    min_identity_link_score: float = 0.2,
) -> bool:
    valid = track.scores >= 0.2
    valid &= body_geometry_frame_valid(
        track.keypoints,
        track.scores,
        track.bboxes,
    )[:, None]
    pose = SampledPose(
        values=torch.from_numpy(
            np.concatenate((track.keypoints, track.scores[..., None]), axis=-1)
        ),
        valid=torch.from_numpy(valid),
        source_frames=tuple(range(track.scores.shape[0])),
    )
    metrics = track_quality(track)
    return (
        external_pose_passes(pose)
        and metrics["active_hand_joint_coverage"] >= min_active_hand_coverage
        and metrics["identity_median_link_score"] >= min_identity_link_score
    )


def write_track_artifact(
    path: str | Path,
    *,
    frame_ids: Sequence[int],
    source_fps: float,
    image_size: tuple[int, int],
    track: SelectedTrack,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Write a pickle-free artifact plus a JSON provenance sidecar."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        format_version=np.asarray(EXTERNAL_POSE_FORMAT_VERSION, dtype=np.int64),
        frame_ids=np.asarray(frame_ids, dtype=np.int64),
        source_fps=np.asarray(source_fps, dtype=np.float64),
        image_size=np.asarray(image_size, dtype=np.int64),
        keypoints=track.keypoints.astype(np.float32, copy=False),
        scores=track.scores.astype(np.float32, copy=False),
        bboxes=track.bboxes.astype(np.float32, copy=False),
        bbox_scores=track.bbox_scores.astype(np.float32, copy=False),
        link_scores=track.link_scores.astype(np.float32, copy=False),
    )
    metadata = {
        **provenance,
        "format_version": EXTERNAL_POSE_FORMAT_VERSION,
        "artifact_sha256": file_sha256(destination),
        "source_fps": source_fps,
        "image_size": list(image_size),
        "frames": len(frame_ids),
        "quality": track_quality(track),
        "passed": track_passes(track),
    }
    destination.with_suffix(destination.suffix + ".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata
