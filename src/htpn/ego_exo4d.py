from __future__ import annotations

import csv
import json
import math
from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from .parts import COCO17_JOINT_NAMES


@dataclass(frozen=True)
class KeystepSegment:
    take_uid: str
    take_name: str
    scenario: str
    start_time: float
    end_time: float
    step_unique_id: int
    label_id: int | None
    step_name: str
    ego_view: str | None = None
    exo_views: tuple[str, ...] = ()

    @property
    def target_id(self) -> int:
        if self.label_id is None:
            raise ValueError("label_id is missing; apply the official label_mapping.csv")
        return self.label_id


@dataclass(frozen=True)
class AnticipationWindow:
    segment: KeystepSegment
    horizon: float
    observation_start: float
    observation_end: float
    teacher_start: float
    teacher_search_start: float
    teacher_end: float
    teacher_requested_end: float


@dataclass(frozen=True)
class TeacherTimeline:
    timestamps: tuple[float, ...]
    valid: tuple[bool, ...]
    search_start_index: int
    boundary_index: int


@dataclass(frozen=True)
class TakeStreams:
    take_uid: str
    take_name: str
    best_exo_camera: str
    ego_camera: str
    exo_video: Path
    ego_video: Path


@dataclass(frozen=True)
class SampledPose:
    values: torch.Tensor
    valid: torch.Tensor
    source_frames: tuple[int | None, ...]


@dataclass(frozen=True)
class EgoExo4DSample:
    """Paths and causal time ranges needed to materialize one training sample."""

    window: AnticipationWindow
    label_id: int
    exo_video: Path
    ego_video: Path
    body_pose: Path
    camera_pose: Path


EGOPOSE_PART_JOINTS = {
    "head": ("nose", "left-eye", "right-eye", "left-ear", "right-ear"),
    "torso": ("left-shoulder", "right-shoulder", "left-hip", "right-hip"),
    "left_elbow": ("left-elbow",),
    "left_wrist": ("left-wrist",),
    "right_elbow": ("right-elbow",),
    "right_wrist": ("right-wrist",),
    "left_knee": ("left-knee",),
    "left_ankle": ("left-ankle",),
    "right_knee": ("right-knee",),
    "right_ankle": ("right-ankle",),
}


def timestamp_to_frame(timestamp: float, fps: float) -> int:
    """Map seconds to the nearest frame with deterministic half-up rounding."""

    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError("timestamp must be finite and non-negative")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    return math.floor(timestamp * fps + 0.5 + 1e-9)


def load_take_streams(
    path: str | Path, *, downscaled: str = "448"
) -> dict[str, TakeStreams]:
    """Resolve synchronized best-exo and Aria RGB paths from takes.json."""

    with Path(path).open(encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, list):
        raise TypeError("takes metadata must contain a top-level list")

    result: dict[str, TakeStreams] = {}
    for take in payload:
        if not isinstance(take, dict) or take.get("is_dropped"):
            continue
        videos = take.get("frame_aligned_videos")
        best_exo = take.get("best_exo")
        if not isinstance(videos, dict) or not isinstance(best_exo, str):
            continue
        exo_streams = videos.get(best_exo)
        if not isinstance(exo_streams, dict) or not exo_streams:
            continue
        exo = next(iter(exo_streams.values()))
        ego_candidates = [
            (camera, streams["rgb"])
            for camera, streams in videos.items()
            if isinstance(streams, dict) and isinstance(streams.get("rgb"), dict)
        ]
        if not isinstance(exo, dict) or not ego_candidates:
            continue
        ego_camera, ego = min(ego_candidates, key=lambda item: item[0])
        exo_relative = exo.get("relative_path")
        ego_relative = ego.get("relative_path")
        if not isinstance(exo_relative, str) or not isinstance(ego_relative, str):
            continue
        base = Path(str(take["root_dir"]))
        if downscaled:
            base = base / "frame_aligned_videos" / "downscaled" / downscaled
            exo_relative = Path(exo_relative).name
            ego_relative = Path(ego_relative).name
        result[str(take["take_uid"])] = TakeStreams(
            take_uid=str(take["take_uid"]),
            take_name=str(take["take_name"]),
            best_exo_camera=best_exo,
            ego_camera=ego_camera,
            exo_video=base / exo_relative,
            ego_video=base / ego_relative,
        )
    return result


def build_sample_manifest(
    windows: Iterable[AnticipationWindow],
    streams: Mapping[str, TakeStreams],
    *,
    data_root: str | Path,
    body_pose_dir: str | Path,
    camera_pose_dir: str | Path,
    require_pose: bool = False,
) -> list[EgoExo4DSample]:
    """Join keysteps, stream paths, labels, and optional EgoPose files."""

    data_root = Path(data_root)
    body_pose_dir = Path(body_pose_dir)
    camera_pose_dir = Path(camera_pose_dir)
    samples: list[EgoExo4DSample] = []
    for window in windows:
        stream = streams.get(window.segment.take_uid)
        if stream is None:
            continue
        if window.segment.label_id is None:
            raise ValueError(
                "sample has no label_id; pass the official step_unique_id-to-label_id "
                "mapping when loading keystep segments"
            )
        body_pose = body_pose_dir / f"{stream.take_uid}.json"
        camera_pose = camera_pose_dir / f"{stream.take_uid}.json"
        if require_pose and not (body_pose.is_file() and camera_pose.is_file()):
            continue
        samples.append(
            EgoExo4DSample(
                window=window,
                label_id=window.segment.label_id,
                exo_video=data_root / stream.exo_video,
                ego_video=data_root / stream.ego_video,
                body_pose=body_pose,
                camera_pose=camera_pose,
            )
        )
    return samples


def _load_pose_payload(path: str | Path) -> dict[int, dict]:
    with Path(path).open(encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise TypeError("EgoPose annotation must contain a frame dictionary")
    return {
        int(frame): entries[0]
        for frame, entries in payload.items()
        if isinstance(entries, list) and entries and isinstance(entries[0], dict)
    }


def _nearest_frame(frame_ids: Sequence[int], target: int, max_delta: int) -> int | None:
    index = bisect_left(frame_ids, target)
    candidates = frame_ids[max(0, index - 1) : min(len(frame_ids), index + 1)]
    if not candidates:
        return None
    nearest = min(candidates, key=lambda frame: (abs(frame - target), frame))
    return nearest if abs(nearest - target) <= max_delta else None


def _sampled_entries(
    frames: Mapping[int, dict],
    timestamps: Sequence[float],
    *,
    source_fps: float,
    max_frame_delta: int,
) -> tuple[list[dict | None], tuple[int | None, ...]]:
    if max_frame_delta < 0:
        raise ValueError("max_frame_delta must be non-negative")
    frame_ids = sorted(frames)
    matched = tuple(
        _nearest_frame(
            frame_ids,
            timestamp_to_frame(timestamp, source_fps),
            max_frame_delta,
        )
        for timestamp in timestamps
    )
    return [frames[frame] if frame is not None else None for frame in matched], matched


def load_egopose_3d(
    path: str | Path,
    timestamps: Sequence[float],
    *,
    source_fps: float = 30.0,
    max_frame_delta: int = 1,
) -> SampledPose:
    """Sample named world-space 3D joints onto a requested timeline."""

    entries, matched = _sampled_entries(
        _load_pose_payload(path),
        timestamps,
        source_fps=source_fps,
        max_frame_delta=max_frame_delta,
    )
    values = torch.zeros(len(timestamps), len(COCO17_JOINT_NAMES), 3)
    valid = torch.zeros(len(timestamps), len(COCO17_JOINT_NAMES), dtype=torch.bool)
    for time_index, entry in enumerate(entries):
        annotation = entry.get("annotation3D") if entry is not None else None
        if not isinstance(annotation, dict):
            continue
        for joint_index, name in enumerate(COCO17_JOINT_NAMES):
            point = annotation.get(name)
            coordinates = (
                (point.get("x"), point.get("y"), point.get("z"))
                if isinstance(point, dict)
                else ()
            )
            if len(coordinates) == 3 and all(
                isinstance(value, (int, float)) and math.isfinite(value)
                for value in coordinates
            ):
                values[time_index, joint_index] = torch.tensor(coordinates)
                valid[time_index, joint_index] = True
    return SampledPose(values=values, valid=valid, source_frames=matched)


def load_egopose_2d(
    path: str | Path,
    camera_pose_path: str | Path,
    timestamps: Sequence[float],
    *,
    camera: str,
    source_fps: float = 30.0,
    max_frame_delta: int = 1,
) -> SampledPose:
    """Sample and normalize camera-space 2D joints to the model's [-1, 1] contract."""

    with Path(camera_pose_path).open(encoding="utf-8") as file:
        cameras = json.load(file)
    camera_data = cameras.get(camera) if isinstance(cameras, dict) else None
    intrinsics = camera_data.get("camera_intrinsics") if isinstance(camera_data, dict) else None
    if not (
        isinstance(intrinsics, list)
        and len(intrinsics) >= 2
        and len(intrinsics[0]) >= 3
        and len(intrinsics[1]) >= 3
    ):
        raise ValueError(f"camera intrinsics are missing for {camera}")
    center_x, center_y = float(intrinsics[0][2]), float(intrinsics[1][2])
    if not math.isfinite(center_x + center_y) or min(center_x, center_y) <= 0:
        raise ValueError("camera principal point must be finite and positive")

    entries, matched = _sampled_entries(
        _load_pose_payload(path),
        timestamps,
        source_fps=source_fps,
        max_frame_delta=max_frame_delta,
    )
    values = torch.zeros(len(timestamps), len(COCO17_JOINT_NAMES), 3)
    valid = torch.zeros(len(timestamps), len(COCO17_JOINT_NAMES), dtype=torch.bool)
    for time_index, entry in enumerate(entries):
        annotation2d = entry.get("annotation2D") if entry is not None else None
        annotation = annotation2d.get(camera) if isinstance(annotation2d, dict) else None
        if not isinstance(annotation, dict):
            continue
        for joint_index, name in enumerate(COCO17_JOINT_NAMES):
            point = annotation.get(name)
            coordinates = (point.get("x"), point.get("y")) if isinstance(point, dict) else ()
            if len(coordinates) == 2 and all(
                isinstance(value, (int, float)) and math.isfinite(value)
                for value in coordinates
            ):
                normalized_x = (coordinates[0] - center_x) / center_x
                normalized_y = (coordinates[1] - center_y) / center_y
                if not (-1 <= normalized_x <= 1 and -1 <= normalized_y <= 1):
                    continue
                values[time_index, joint_index] = torch.tensor(
                    (normalized_x, normalized_y, 1.0)
                )
                valid[time_index, joint_index] = True
    return SampledPose(values=values, valid=valid, source_frames=matched)


def audit_egopose_coverage(
    windows: Sequence[AnticipationWindow],
    pose_dir: str | Path,
    *,
    fps: float = 30.0,
    source_fps: float | None = None,
    max_source_frame_delta: int = 0,
    min_baseline_frames: int | None = None,
    min_search_frames: int = 3,
    max_gap_frames: int = 6,
) -> dict[str, object]:
    """Measure teacher-frame coverage for each anticipation window."""

    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    source_fps = fps if source_fps is None else source_fps
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("source_fps must be finite and positive")
    if (
        max_source_frame_delta < 0
        or (min_baseline_frames is not None and min_baseline_frames < 1)
        or min_search_frames < 1
        or max_gap_frames < 0
    ):
        raise ValueError("coverage frame limits are invalid")
    minimum_baseline = max(
        min_baseline_frames or 0,
        4,
        math.ceil(0.15 * fps),
        min_search_frames + 1,
    )
    pose_dir = Path(pose_dir)
    frame_cache: dict[str, dict[int, set[str]] | None] = {}

    def available_joints(take_uid: str) -> dict[int, set[str]] | None:
        if take_uid in frame_cache:
            return frame_cache[take_uid]
        path = pose_dir / f"{take_uid}.json"
        if not path.is_file():
            frame_cache[take_uid] = None
            return None
        with path.open(encoding="utf-8") as file:
            payload = json.load(file)
        if not isinstance(payload, dict):
            raise TypeError(f"EgoPose file must contain a frame dictionary: {path}")
        frames: dict[int, set[str]] = {}
        for frame, entries in payload.items():
            if not isinstance(entries, list) or not entries or not isinstance(entries[0], dict):
                continue
            annotation = entries[0].get("annotation3D")
            if not isinstance(annotation, dict):
                continue
            finite_joints = set()
            for name, point in annotation.items():
                if not isinstance(point, dict):
                    continue
                coordinates = (point.get("x"), point.get("y"), point.get("z"))
                if all(
                    isinstance(value, (int, float)) and math.isfinite(value)
                    for value in coordinates
                ):
                    finite_joints.add(str(name).lower().replace("_", "-"))
            if finite_joints:
                frames[int(frame)] = finite_joints
        frame_cache[take_uid] = frames
        return frames

    def bounded_support(observed: list[bool]) -> list[bool]:
        left = -1
        left_indices = []
        for index, value in enumerate(observed):
            left = index if value else left
            left_indices.append(left)
        right = len(observed)
        right_indices = [right] * len(observed)
        for index in range(len(observed) - 1, -1, -1):
            right = index if observed[index] else right
            right_indices[index] = right
        return [
            value
            or (
                left_indices[index] >= 0
                and right_indices[index] < len(observed)
                and right_indices[index] - left_indices[index] - 1 <= max_gap_frames
            )
            for index, value in enumerate(observed)
        ]

    def coverage(
        available: list[bool], search_start: int, valid_end: int
    ) -> tuple[bool, bool, bool]:
        motion = [False] + [
            available[index] and available[index - 1]
            for index in range(1, len(available))
        ]
        baseline_ok = sum(motion[1:search_start]) >= minimum_baseline
        raw_search_ok = sum(motion[search_start : valid_end + 1]) >= min_search_frames
        prefix_motion = current_gap = 0
        previous = available[search_start - 1]
        for is_available in available[search_start : valid_end + 1]:
            if is_available:
                prefix_motion += int(previous)
                current_gap = 0
            else:
                current_gap += 1
                if current_gap > max_gap_frames:
                    break
            previous = is_available
        return baseline_ok, raw_search_ok, prefix_motion >= min_search_frames

    usable_by_part = {name: 0 for name in (*EGOPOSE_PART_JOINTS, "root")}
    with_file = with_any_pose = with_baseline = with_search = bounded_search = usable = 0
    all_parts_usable = all_required_usable = 0
    for window in windows:
        joints_by_frame = available_joints(window.segment.take_uid)
        if joints_by_frame is None:
            continue
        with_file += 1
        timeline = build_teacher_timeline(window, fps=fps)
        source_ids = sorted(joints_by_frame)
        frame_numbers = [
            _nearest_frame(
                source_ids,
                timestamp_to_frame(time, source_fps),
                max_source_frame_delta,
            )
            for time in timeline.timestamps
        ]
        valid_end = max(index for index, value in enumerate(timeline.valid) if value)
        frame_joints = [
            joints_by_frame.get(frame, set()) if frame is not None else set()
            for frame in frame_numbers
        ]
        if any(frame_joints[index] for index in range(valid_end + 1)):
            with_any_pose += 1
        hip_observed = [
            is_valid and {"left-hip", "right-hip"} <= joints
            for is_valid, joints in zip(timeline.valid, frame_joints)
        ]
        shoulder_observed = [
            is_valid and {"left-shoulder", "right-shoulder"} <= joints
            for is_valid, joints in zip(timeline.valid, frame_joints)
        ]
        hip_coverage = sum(hip_observed)
        shoulder_coverage = sum(shoulder_observed)
        anchor_observed = (
            hip_observed
            if hip_coverage > 0 and 2 * hip_coverage >= shoulder_coverage
            else shoulder_observed
        )
        anchor_supported = bounded_support(anchor_observed)
        search_start = timeline.search_start_index
        boundary_joints = frame_joints[search_start] & frame_joints[search_start - 1]
        signal_results: dict[str, tuple[bool, bool, bool]] = {}
        for name, required_joints in EGOPOSE_PART_JOINTS.items():
            fixed_joints = set(required_joints) & boundary_joints
            available = [
                supported and bool(fixed_joints) and fixed_joints <= joints
                for supported, joints in zip(anchor_supported, frame_joints)
            ]
            signal_results[name] = coverage(
                available, timeline.search_start_index, valid_end
            )
        root_available = [
            supported and bool(joints)
            for supported, joints in zip(anchor_supported, frame_joints)
        ]
        signal_results["root"] = coverage(
            root_available, timeline.search_start_index, valid_end
        )
        if any(result[0] for result in signal_results.values()):
            with_baseline += 1
        if any(result[1] for result in signal_results.values()):
            with_search += 1
        if any(result[2] for result in signal_results.values()):
            bounded_search += 1
        usable_signals = {
            name for name, result in signal_results.items() if result[0] and result[2]
        }
        for name in usable_signals:
            usable_by_part[name] += 1
        if usable_signals:
            usable += 1
        if set(EGOPOSE_PART_JOINTS) <= usable_signals:
            all_parts_usable += 1
        if {*EGOPOSE_PART_JOINTS, "root"} <= usable_signals:
            all_required_usable += 1

    total = len(windows)
    return {
        "pose_files": sum(frames is not None for frames in frame_cache.values()),
        "teacher_windows_with_pose_file": with_file,
        "teacher_windows_with_any_3d": with_any_pose,
        "teacher_windows_with_baseline": with_baseline,
        "teacher_windows_with_search": with_search,
        "teacher_windows_with_bounded_search_gaps": bounded_search,
        "teacher_usable_windows": usable,
        "teacher_usable_fraction": usable / total if total else 0.0,
        "teacher_usable_by_part": usable_by_part,
        "teacher_usable_all_parts": all_parts_usable,
        "teacher_usable_all_required_parts": all_required_usable,
        "teacher_root_usable_windows": usable_by_part["root"],
    }


def load_label_mapping(path: str | Path) -> dict[int, int]:
    """Read official step_unique_id -> contiguous label_id mappings."""

    mapping: dict[int, int] = {}
    label_ids: set[int] = set()
    with Path(path).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if "step_unique_id" not in row or "label_id" not in row:
                raise ValueError("label mapping must contain step_unique_id and label_id")
            step_id = int(row["step_unique_id"])
            label_id = int(row["label_id"])
            if step_id in mapping or label_id in label_ids:
                raise ValueError("label mapping contains duplicate ids")
            mapping[step_id] = label_id
            label_ids.add(label_id)
    if not mapping or label_ids != set(range(len(label_ids))):
        raise ValueError("label_id values must be contiguous and start at zero")
    return mapping


def _segment_from_row(
    row: dict,
    *,
    take: dict | None = None,
    label_mapping: Mapping[int, int] | None = None,
) -> KeystepSegment:
    take = take or row
    paths = tuple(row.get("segment_name_list", ()))
    ego_view = row.get("ego_segment_name")
    exo_views = tuple(path for path in paths if path != ego_view and "aria" not in path.lower())
    step_unique_id = int(row["step_unique_id"])
    raw_label = row.get("label_id")
    label_id = int(raw_label) if raw_label is not None else None
    if label_id is None and label_mapping is not None:
        label_id = label_mapping.get(step_unique_id)
    segment = KeystepSegment(
        take_uid=str(row.get("take_uid", take.get("take_uid", ""))),
        take_name=str(row.get("take_name", take.get("take_name", ""))),
        scenario=str(row.get("scenario_name", take.get("scenario", "unknown"))),
        start_time=float(row["start_time"]),
        end_time=float(row["end_time"]),
        step_unique_id=step_unique_id,
        label_id=label_id,
        step_name=str(row["step_name"]),
        ego_view=ego_view,
        exo_views=exo_views,
    )
    if not segment.take_uid or not segment.take_name:
        raise ValueError("keystep segment is missing take_uid or take_name")
    if segment.start_time < 0 or segment.end_time <= segment.start_time:
        times = (segment.start_time, segment.end_time)
        raise ValueError(f"invalid times for {segment.take_name}: {times}")
    return segment


def load_keystep_segments(
    path: str | Path,
    *,
    label_mapping: Mapping[int, int] | None = None,
    skip_invalid: bool = False,
) -> list[KeystepSegment]:
    """Read either official benchmark segments or raw keystep annotations."""

    with Path(path).open(encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise TypeError("keystep annotations must contain a top-level object")

    rows: list[tuple[dict, dict | None]]
    if isinstance(payload.get("segments"), list):
        rows = [(row, None) for row in payload["segments"]]
    else:
        annotations = payload.get("annotations")
        if not isinstance(annotations, dict):
            raise TypeError("expected top-level 'segments' list or 'annotations' object")
        rows = [
            (row, take)
            for take in annotations.values()
            for row in take.get("segments", ())
        ]

    segments: list[KeystepSegment] = []
    for row, take in rows:
        try:
            segments.append(
                _segment_from_row(row, take=take, label_mapping=label_mapping)
            )
        except (KeyError, TypeError, ValueError):
            if not skip_invalid:
                raise
    return segments


def build_anticipation_windows(
    segments: Iterable[KeystepSegment],
    *,
    observation_seconds: float,
    horizons: tuple[float, ...],
    teacher_pre_seconds: float = 1.0,
    onset_search_pre_seconds: float = 0.5,
    teacher_post_seconds: float = 1.0,
) -> list[AnticipationWindow]:
    """Cut past-only exo windows ending h seconds before each official keystep."""

    numeric_options = (
        observation_seconds,
        teacher_pre_seconds,
        onset_search_pre_seconds,
        teacher_post_seconds,
        *horizons,
    )
    if not all(math.isfinite(value) for value in numeric_options):
        raise ValueError("window durations and horizons must be finite")
    if observation_seconds <= 0:
        raise ValueError("observation_seconds must be positive")
    if teacher_pre_seconds <= onset_search_pre_seconds or onset_search_pre_seconds < 0:
        raise ValueError("teacher pre-window must contain a non-empty baseline")
    if teacher_post_seconds <= 0:
        raise ValueError("teacher pre/post seconds are invalid")
    if not horizons or any(
        horizon <= 0 or horizon < onset_search_pre_seconds for horizon in horizons
    ):
        raise ValueError("horizons must not overlap the onset-search teacher window")

    windows: list[AnticipationWindow] = []
    for segment in segments:
        for horizon in horizons:
            observation_end = segment.start_time - horizon
            observation_start = observation_end - observation_seconds
            if observation_start < 0:
                continue
            teacher_requested_end = segment.start_time + teacher_post_seconds
            windows.append(
                AnticipationWindow(
                    segment=segment,
                    horizon=horizon,
                    observation_start=observation_start,
                    observation_end=observation_end,
                    teacher_start=max(0, segment.start_time - teacher_pre_seconds),
                    teacher_search_start=max(
                        0, segment.start_time - onset_search_pre_seconds
                    ),
                    teacher_end=min(segment.end_time, teacher_requested_end),
                    teacher_requested_end=teacher_requested_end,
                )
            )
    return windows


def build_teacher_timeline(
    window: AnticipationWindow, *, fps: float
) -> TeacherTimeline:
    """Keep a fixed requested teacher axis and mask its unavailable suffix."""

    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")
    duration = window.teacher_requested_end - window.teacher_start
    num_frames = math.floor(duration * fps + 1e-9) + 1
    timestamps = tuple(window.teacher_start + index / fps for index in range(num_frames))
    valid = tuple(time <= window.teacher_end + 1e-9 for time in timestamps)
    search_start_index = timestamp_to_frame(
        window.teacher_search_start - window.teacher_start, fps
    )
    search_start_index = min(max(search_start_index, 1), num_frames - 1)
    boundary_index = timestamp_to_frame(
        window.segment.start_time - window.teacher_start, fps
    )
    boundary_index = min(max(boundary_index, 0), num_frames - 1)
    return TeacherTimeline(
        timestamps=timestamps,
        valid=valid,
        search_start_index=search_start_index,
        boundary_index=boundary_index,
    )
