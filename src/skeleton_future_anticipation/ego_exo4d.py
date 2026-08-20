from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path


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


def audit_egopose_coverage(
    windows: Sequence[AnticipationWindow],
    pose_dir: str | Path,
    *,
    fps: float = 30.0,
    min_baseline_frames: int = 5,
    min_duration_seconds: float = 0.1,
    max_gap_frames: int = 6,
) -> dict[str, object]:
    """Measure teacher-frame coverage for each anticipation window."""

    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if not math.isfinite(min_duration_seconds) or min_duration_seconds <= 0:
        raise ValueError("min_duration_seconds must be finite and positive")
    if min_baseline_frames < 1 or max_gap_frames < 0:
        raise ValueError("coverage frame limits are invalid")
    min_search_frames = max(2, math.ceil(min_duration_seconds * fps))
    min_baseline_frames = max(min_baseline_frames, min_search_frames + 1)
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
        baseline_ok = sum(motion[1:search_start]) >= min_baseline_frames
        raw_search_ok = sum(motion[search_start : valid_end + 1]) >= min_search_frames
        prefix_motion = 0
        for is_valid_motion in motion[search_start : valid_end + 1]:
            if not is_valid_motion:
                break
            prefix_motion += 1
        return baseline_ok, raw_search_ok, prefix_motion >= min_search_frames

    usable_by_part = {name: 0 for name in (*EGOPOSE_PART_JOINTS, "root")}
    with_file = with_any_pose = with_baseline = with_search = contiguous_search = usable = 0
    all_parts_usable = all_required_usable = 0
    for window in windows:
        joints_by_frame = available_joints(window.segment.take_uid)
        if joints_by_frame is None:
            continue
        with_file += 1
        timeline = build_teacher_timeline(window, fps=fps)
        frame_numbers = [timestamp_to_frame(time, fps) for time in timeline.timestamps]
        valid_end = max(index for index, value in enumerate(timeline.valid) if value)
        frame_joints = [joints_by_frame.get(frame, set()) for frame in frame_numbers]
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
        signal_results: dict[str, tuple[bool, bool, bool]] = {}
        for name, required_joints in EGOPOSE_PART_JOINTS.items():
            search_start = timeline.search_start_index
            boundary_joints = (
                frame_joints[search_start] & frame_joints[search_start - 1]
            )
            fixed_joints = set(required_joints) & boundary_joints
            if not (
                anchor_supported[search_start]
                and anchor_supported[search_start - 1]
            ):
                fixed_joints.clear()
            available = [
                supported and bool(fixed_joints) and fixed_joints <= joints
                for supported, joints in zip(anchor_supported, frame_joints)
            ]
            signal_results[name] = coverage(
                available, search_start, valid_end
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
            contiguous_search += 1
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
        "teacher_windows_with_contiguous_search": contiguous_search,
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
    if label_id is not None and label_id < 0:
        raise ValueError("label_id must be non-negative")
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
) -> list[KeystepSegment]:
    """Read either official benchmark segments or raw keystep annotations."""

    with Path(path).open(encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise TypeError("keystep annotations must contain a top-level object")

    if isinstance(payload.get("segments"), list):
        return [
            _segment_from_row(row, label_mapping=label_mapping)
            for row in payload["segments"]
        ]

    annotations = payload.get("annotations")
    if isinstance(annotations, dict):
        return [
            _segment_from_row(row, take=take, label_mapping=label_mapping)
            for take in annotations.values()
            for row in take.get("segments", ())
        ]

    raise ValueError("expected top-level 'segments' list or 'annotations' object")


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
