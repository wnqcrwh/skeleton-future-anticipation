from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from skeleton_future_anticipation.ego_exo4d import (
    FUTURE_POSE_POST_ACTION_SECONDS,
    FUTURE_POSE_PRE_ACTION_SECONDS,
    FUTURE_POSE_TRANSITION_STEPS,
    build_future_pose_timestamps,
    file_sha256,
    load_usable_annotation_manifest,
    timestamp_to_frame,
)
from skeleton_future_anticipation.external_pose import EXTERNAL_POSE_FORMAT_VERSION

IDENTITY_ANCHOR_FRAMES = 8
MAX_IDENTITY_ANCHOR_SECONDS = 1.0


def _annotation_times(key: str, take_uid: str, step_unique_id: int) -> tuple[float, float]:
    parts = key.rsplit("|", 3)
    if len(parts) != 4:
        raise ValueError(f"invalid annotation key: {key}")
    raw_take, raw_step, raw_start, raw_end = parts
    if raw_take != take_uid or int(raw_step) != step_unique_id:
        raise ValueError(f"annotation key identity disagrees with its manifest entry: {key}")
    start, end = float(raw_start), float(raw_end)
    if not all(math.isfinite(value) for value in (start, end)) or not 0 <= start < end:
        raise ValueError(f"annotation key times are invalid: {key}")
    return start, end


def _core_track_frames(
    path: Path, expected_sha256: str, source_fps: float
) -> tuple[set[int], set[int]]:
    if not path.is_file() or file_sha256(path) != expected_sha256:
        raise ValueError(f"frozen core pose artifact is missing or has drifted: {path}")
    with np.load(path, allow_pickle=False) as artifact:
        version = np.asarray(artifact["format_version"])
        frame_ids = np.asarray(artifact["frame_ids"])
        artifact_fps = np.asarray(artifact["source_fps"])
        scores = np.asarray(artifact["scores"])
        bboxes = np.asarray(artifact["bboxes"])
        bbox_scores = np.asarray(artifact["bbox_scores"])
    if version.shape != () or int(version) != EXTERNAL_POSE_FORMAT_VERSION:
        raise ValueError(f"unsupported core pose artifact: {path}")
    if (
        artifact_fps.shape != ()
        or not math.isclose(float(artifact_fps), source_fps, rel_tol=0, abs_tol=1e-6)
        or frame_ids.ndim != 1
        or not np.issubdtype(frame_ids.dtype, np.integer)
        or frame_ids.size == 0
        or np.any(frame_ids < 0)
        or np.any(frame_ids[1:] <= frame_ids[:-1])
        or scores.shape != (frame_ids.size, 133)
        or bboxes.shape != (frame_ids.size, 4)
        or bbox_scores.shape != (frame_ids.size,)
        or not all(np.isfinite(value).all() for value in (scores, bboxes, bbox_scores))
    ):
        raise ValueError(f"core pose frame axis is invalid: {path}")
    anchor_valid = (
        ((scores[:, :17] >= 0.2).sum(axis=1) >= 3)
        & (bbox_scores >= 0.2)
        & np.all(bboxes[:, 2:] > bboxes[:, :2], axis=1)
    )
    return (
        {int(value) for value in frame_ids},
        {int(value) for value in frame_ids[anchor_valid]},
    )


def _merge_frame_intervals(intervals: list[tuple[int, int]]) -> list[list[int]]:
    merged: list[list[int]] = []
    for first, last in sorted(intervals):
        if merged and first <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], last)
        else:
            merged.append([first, last])
    return merged


def _add_identity_anchors(
    intervals: list[tuple[int, int]],
    anchor_frames: set[int],
    *,
    source_fps: float,
) -> list[list[int]]:
    expanded: list[tuple[int, int]] = []
    ordered_anchors = sorted(anchor_frames)
    max_span = math.ceil(MAX_IDENTITY_ANCHOR_SECONDS * source_fps)
    for first, last in _merge_frame_intervals(intervals):
        preceding = [frame for frame in ordered_anchors if frame < first]
        selected = preceding[-IDENTITY_ANCHOR_FRAMES:]
        if len(selected) < IDENTITY_ANCHOR_FRAMES or first - selected[0] > max_span:
            raise ValueError(
                f"future interval lacks eight recent frozen identity-anchor frames: {first}-{last}"
            )
        expanded.append((selected[0], last))
    anchored = _merge_frame_intervals(expanded)
    for first, last in anchored:
        overlap = sum(first <= frame <= last for frame in anchor_frames)
        if overlap < IDENTITY_ANCHOR_FRAMES:
            raise RuntimeError("anchored future interval lost its frozen identity overlap")
    return anchored


def _tracker_interval_times(first: int, last: int, source_fps: float) -> tuple[float, float]:
    """Encode inclusive integer frames for the tracker's ceil/floor reader."""

    if not 0 <= first <= last or not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("tracker interval frame bounds are invalid")
    return max(0.0, (first - 0.25) / source_fps), (last + 0.25) / source_fps


def plan_future_pose_intervals(args: argparse.Namespace) -> dict[str, object]:
    if args.transition_steps < 2 or not math.isfinite(args.source_fps) or args.source_fps <= 0:
        raise ValueError("future target steps and source FPS are invalid")
    if min(args.pre_action_seconds, args.post_action_seconds) < 0:
        raise ValueError("future target offsets must be non-negative")
    if args.output.is_file() and not args.overwrite:
        raise ValueError("future interval output already exists; pass --overwrite to replace it")

    split_inputs = (
        ("train", args.train_usable_manifest, args.train_core_pose_dir),
        ("val", args.val_usable_manifest, args.val_core_pose_dir),
    )
    raw_intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    missing_targets: dict[str, set[int]] = defaultdict(set)
    target_frames: dict[str, set[int]] = defaultdict(set)
    take_splits: dict[str, str] = {}
    core_cache: dict[tuple[Path, str], tuple[set[int], set[int]]] = {}
    core_anchor_frames: dict[str, set[int]] = {}
    core_hashes: dict[str, str] = {}
    sources: dict[str, dict[str, object]] = {}
    annotation_count = 0

    for split, manifest_path, core_dir in split_inputs:
        metadata, entries = load_usable_annotation_manifest(
            manifest_path,
            expected_split=split,
        )
        manifest_fps = float(metadata["preflight_contract"]["source_pose_fps"])
        if not math.isclose(manifest_fps, args.source_fps, rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"{split} manifest source FPS differs from the future plan")
        sources[split] = {
            "usable_manifest_sha256": file_sha256(manifest_path),
            "mapping_sha256": metadata["mapping_sha256"],
            "annotations_sha256": metadata["annotations_sha256"],
            "takes_sha256": metadata["takes_sha256"],
            "calibration_manifest_sha256": metadata["calibration_manifest_sha256"],
            "annotations": len(entries),
        }
        annotation_count += len(entries)
        for entry in entries:
            previous_split = take_splits.setdefault(entry.take_uid, split)
            if previous_split != split:
                raise ValueError(f"take occurs in both train and val manifests: {entry.take_uid}")
            if entry.tracked_pose_path is None or entry.tracked_pose_sha256 is None:
                raise ValueError("usable manifest does not freeze its core pose dependency")
            core_path = core_dir / entry.tracked_pose_path
            cache_key = (core_path, entry.tracked_pose_sha256)
            if cache_key not in core_cache:
                core_cache[cache_key] = _core_track_frames(
                    core_path, entry.tracked_pose_sha256, args.source_fps
                )
            core_frames, valid_anchor_frames = core_cache[cache_key]
            previous_anchor_frames = core_anchor_frames.setdefault(
                entry.take_uid, valid_anchor_frames
            )
            if previous_anchor_frames != valid_anchor_frames:
                raise ValueError(f"take refers to inconsistent core tracks: {entry.take_uid}")
            core_hashes[entry.take_uid] = entry.tracked_pose_sha256
            action_start, action_end = _annotation_times(
                entry.annotation_key, entry.take_uid, entry.step_unique_id
            )
            target_timestamps = build_future_pose_timestamps(
                action_start,
                action_end,
                transition_steps=args.transition_steps,
                pre_action_seconds=args.pre_action_seconds,
                post_action_seconds=args.post_action_seconds,
            )
            frames = {
                timestamp_to_frame(timestamp, args.source_fps)
                for timestamp in target_timestamps
                if timestamp_to_frame(timestamp, args.source_fps) / args.source_fps
                <= action_end + 1e-9
            }
            target_frames[entry.take_uid].update(frames)
            missing = frames - core_frames
            missing_targets[entry.take_uid].update(missing)
            if missing:
                # One continuous envelope preserves RTMW identity through the missing targets.
                raw_intervals[entry.take_uid].append((min(missing), max(missing)))

    rows: list[dict[str, object]] = []
    tracker_frames = 0
    planned_anchor_frames = 0
    for take_uid, intervals in sorted(raw_intervals.items()):
        merged = _add_identity_anchors(
            intervals,
            core_anchor_frames[take_uid],
            source_fps=args.source_fps,
        )
        for index, (first, last) in enumerate(merged):
            tracker_frames += last - first + 1
            planned_anchor_frames += sum(
                first <= frame <= last for frame in core_anchor_frames[take_uid]
            )
            # Pad by a quarter frame so the tracker's ceil/floor conversion
            # includes the exact integer endpoints despite decimal roundoff.
            start_time, end_time = _tracker_interval_times(first, last, args.source_fps)
            rows.append(
                {
                    "split": take_splits[take_uid],
                    "interval_id": f"future:{take_uid}:{index:04d}",
                    "take_uid": take_uid,
                    "start_time": f"{start_time:.17g}",
                    "end_time": f"{end_time:.17g}",
                }
            )
    if not rows:
        raise ValueError("all future target frames already exist in the frozen core artifacts")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("split", "interval_id", "take_uid", "start_time", "end_time"),
        )
        writer.writeheader()
        writer.writerows(rows)
    core_manifest = json.dumps(core_hashes, sort_keys=True, separators=(",", ":")).encode()
    report: dict[str, object] = {
        "format_version": 1,
        "stage": "future_pose_interval_plan",
        "intervals_sha256": file_sha256(args.output),
        "sources": sources,
        "core_pose_manifest_sha256": hashlib.sha256(core_manifest).hexdigest(),
        "target_contract": {
            "transition_steps": args.transition_steps,
            "pre_action_seconds": args.pre_action_seconds,
            "post_action_seconds": args.post_action_seconds,
            "source_fps": args.source_fps,
            "frame_rounding": "nearest_half_up",
            "interval_end": "action_start + post_action_seconds",
            "supervision_mask": "rounded_source_frame / source_fps <= action_end",
            "identity_anchor_frames_per_interval": IDENTITY_ANCHOR_FRAMES,
            "max_identity_anchor_seconds": MAX_IDENTITY_ANCHOR_SECONDS,
        },
        "annotations": annotation_count,
        "takes": len(take_splits),
        "takes_requiring_refill": len(raw_intervals),
        "unique_target_frames": sum(len(frames) for frames in target_frames.values()),
        "missing_exact_target_frames": sum(len(frames) for frames in missing_targets.values()),
        "planned_tracker_frames": tracker_frames,
        "planned_identity_anchor_frames": planned_anchor_frames,
        "intervals": len(rows),
    }
    metadata_path = args.output.with_suffix(args.output.suffix + ".metadata.json")
    metadata_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plan the isolated RTMW refill needed by the future-pose teacher."
    )
    parser.add_argument("--train-usable-manifest", type=Path, required=True)
    parser.add_argument("--val-usable-manifest", type=Path, required=True)
    parser.add_argument("--train-core-pose-dir", type=Path, required=True)
    parser.add_argument("--val-core-pose-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-fps", type=float, default=15.0)
    parser.add_argument("--transition-steps", type=int, default=FUTURE_POSE_TRANSITION_STEPS)
    parser.add_argument("--pre-action-seconds", type=float, default=FUTURE_POSE_PRE_ACTION_SECONDS)
    parser.add_argument(
        "--post-action-seconds", type=float, default=FUTURE_POSE_POST_ACTION_SECONDS
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    print(json.dumps(plan_future_pose_intervals(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
