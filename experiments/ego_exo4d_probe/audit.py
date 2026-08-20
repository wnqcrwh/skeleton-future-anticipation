from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from skeleton_future_anticipation.ego_exo4d import (
    audit_egopose_coverage,
    build_anticipation_windows,
    load_keystep_segments,
    load_label_mapping,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Ego-Exo4D keysteps for anticipation")
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--observation-seconds", type=float, default=4.0)
    parser.add_argument("--horizons", type=float, nargs="+", default=(0.5, 1.0, 2.0))
    parser.add_argument("--teacher-pre-seconds", type=float, default=1.0)
    parser.add_argument("--onset-search-pre-seconds", type=float, default=0.5)
    parser.add_argument("--teacher-post-seconds", type=float, default=1.0)
    parser.add_argument("--pose-dir", type=Path)
    parser.add_argument("--pose-fps", type=float, default=10.0)
    parser.add_argument("--pose-source-fps", type=float, default=30.0)
    parser.add_argument("--max-source-frame-delta", type=int, default=1)
    parser.add_argument("--onset-min-duration", type=float, default=0.1)
    parser.add_argument("--max-pose-gap-frames", type=int, default=2)
    parser.add_argument("--label-mapping", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    horizons = tuple(args.horizons)
    mapping = load_label_mapping(args.label_mapping) if args.label_mapping else None
    with args.annotations.open(encoding="utf-8") as file:
        raw_payload = json.load(file)
    raw_segments = raw_payload.get("segments")
    if isinstance(raw_segments, list):
        raw_segment_count = len(raw_segments)
    else:
        raw_annotations = raw_payload.get("annotations", {})
        raw_segment_count = sum(
            len(take.get("segments", ())) for take in raw_annotations.values()
        )
    segments = load_keystep_segments(
        args.annotations, label_mapping=mapping, skip_invalid=True
    )
    windows = build_anticipation_windows(
        segments,
        observation_seconds=args.observation_seconds,
        horizons=horizons,
        teacher_pre_seconds=args.teacher_pre_seconds,
        onset_search_pre_seconds=args.onset_search_pre_seconds,
        teacher_post_seconds=args.teacher_post_seconds,
    )
    per_horizon = Counter(window.horizon for window in windows)
    usable_takes = {window.segment.take_uid for window in windows}
    pose_coverage = None
    if args.pose_dir:
        pose_coverage = audit_egopose_coverage(
            windows,
            args.pose_dir,
            fps=args.pose_fps,
            source_fps=args.pose_source_fps,
            max_source_frame_delta=args.max_source_frame_delta,
            min_duration_seconds=args.onset_min_duration,
            max_gap_frames=args.max_pose_gap_frames,
        )

    report = {
        "segments": len(segments),
        "invalid_segments_skipped": raw_segment_count - len(segments),
        "unique_raw_steps": len({segment.step_unique_id for segment in segments}),
        "mapped_labels": len(
            {segment.label_id for segment in segments if segment.label_id is not None}
        ),
        "segments_with_mapped_labels": sum(
            segment.label_id is not None for segment in segments
        ),
        "takes": len({segment.take_uid for segment in segments}),
        "scenarios": dict(sorted(Counter(segment.scenario for segment in segments).items())),
        "segments_with_ego_path": sum(segment.ego_view is not None for segment in segments),
        "segments_with_exo_paths": sum(bool(segment.exo_views) for segment in segments),
        "observation_seconds": args.observation_seconds,
        "windows": len(windows),
        "windows_per_horizon": {str(value): per_horizon[value] for value in horizons},
        "full_teacher_windows": sum(
            window.teacher_end >= window.teacher_requested_end for window in windows
        ),
        "censored_teacher_windows": sum(
            window.teacher_end < window.teacher_requested_end for window in windows
        ),
        "too_early_per_horizon": {
            str(value): len(segments) - per_horizon[value] for value in horizons
        },
        "usable_takes": len(usable_takes),
        "usable_takes_with_pose": (
            pose_coverage["pose_files"] if pose_coverage is not None else None
        ),
    }
    if pose_coverage is not None:
        report.update(pose_coverage)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
