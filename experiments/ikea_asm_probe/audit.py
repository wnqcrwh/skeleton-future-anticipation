#!/usr/bin/env python3
"""Audit IKEA ASM segment annotations and temporal-window feasibility."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load_segments(path: Path) -> tuple[list[dict], list[str]]:
    data = json.loads(path.read_text())
    database = data.get("database")
    if not isinstance(database, dict):
        raise ValueError("expected an ActivityNet-style top-level 'database' object")

    rows: list[dict] = []
    errors: list[str] = []
    for video, metadata in database.items():
        annotations = metadata.get("annotation", [])
        if not isinstance(annotations, list):
            errors.append(f"{video}: annotation is not a list")
            continue
        for index, annotation in enumerate(annotations):
            segment = annotation.get("segment", [])
            label = annotation.get("label")
            if (
                label is None
                or not isinstance(segment, list)
                or len(segment) != 2
                or not all(isinstance(value, (int, float)) for value in segment)
                or segment[1] <= segment[0]
            ):
                errors.append(f"{video}[{index}]: invalid label or segment")
                continue
            rows.append(
                {
                    "video": video,
                    "subset": metadata.get("subset", "unknown"),
                    "label": str(label),
                    "start": int(segment[0]),
                    "end": int(segment[1]),
                }
            )
    return rows, errors


def pose_summary(pose_dir: Path | None) -> dict | None:
    if pose_dir is None:
        return None
    files = sorted(pose_dir.rglob("*.json"))
    result: dict = {"json_files": len(files)}
    if not files:
        return result
    sample = json.loads(files[0].read_text())
    result["sample_file"] = str(files[0])
    if isinstance(sample, dict) and isinstance(sample.get("people"), list):
        people = sample["people"]
        result["sample_people"] = len(people)
        if people and isinstance(people[0].get("pose_keypoints_2d"), list):
            result["sample_joints_2d"] = len(people[0]["pose_keypoints_2d"]) // 3
    return result


def summarize(rows: list[dict], errors: list[str], observation: int, horizons: list[int]) -> dict:
    by_video: dict[str, list[dict]] = {}
    for row in rows:
        by_video.setdefault(row["video"], []).append(row)

    transitions: Counter[str] = Counter()
    usable = {str(horizon): 0 for horizon in horizons}
    for segments in by_video.values():
        segments.sort(key=lambda row: row["start"])
        for left, right in zip(segments, segments[1:]):
            if left["label"] != right["label"]:
                transitions[f"{left['label']} -> {right['label']}"] += 1
        final_frame = max(row["end"] for row in segments)
        for horizon in horizons:
            # One endpoint per frame once both observed history and future target exist.
            usable[str(horizon)] += max(0, final_frame - horizon - observation + 1)

    labels = Counter(row["label"] for row in rows)
    durations = [row["end"] - row["start"] for row in rows]
    return {
        "videos": len(by_video),
        "segments": len(rows),
        "classes": len(labels),
        "subsets": dict(Counter(row["subset"] for row in rows)),
        "duration_frames": {
            "min": min(durations, default=0),
            "mean": round(sum(durations) / len(durations), 2) if durations else 0,
            "max": max(durations, default=0),
        },
        "top_labels": labels.most_common(10),
        "top_transitions": transitions.most_common(10),
        "observation_frames": observation,
        "usable_window_endpoints_by_horizon": usable,
        "invalid_annotations": errors[:20],
        "invalid_annotation_count": len(errors),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("segments", type=Path, help="path to IKEA ASM gt_segments.json")
    parser.add_argument("--pose-dir", type=Path, help="optional directory of OpenPose JSON files")
    parser.add_argument("--observation", type=int, default=120, help="observed history in frames")
    parser.add_argument("--horizons", type=int, nargs="+", default=[15, 30, 60])
    args = parser.parse_args()
    if args.observation < 1 or any(horizon < 1 for horizon in args.horizons):
        parser.error("observation and horizons must be positive frame counts")

    rows, errors = load_segments(args.segments)
    report = summarize(rows, errors, args.observation, args.horizons)
    pose = pose_summary(args.pose_dir)
    if pose is not None:
        report["pose"] = pose
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
