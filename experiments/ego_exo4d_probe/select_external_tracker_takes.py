from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from skeleton_future_anticipation.config import SkeletonFutureConfig
from skeleton_future_anticipation.ego_exo4d import (
    REQUIRED_HORIZONS,
    AnticipationAnnotationGroup,
    annotation_key,
    build_annotation_groups,
    build_anticipation_windows,
    file_sha256,
    load_keystep_segments,
    load_label_mapping,
    load_take_streams,
)

MANIFEST_HEADER = re.compile(
    r"^# vizo-manifest format=\d+ dataset=(?P<dataset>\S+) "
    r"release=(?P<release>\S+)"
)


@dataclass(frozen=True)
class ManifestRow:
    path: str
    size: int
    part: str
    uid: str
    view: str
    file_type: str


@dataclass(frozen=True)
class SelectionInputs:
    data_root: Path
    manifest: Path
    label_mapping: Path
    train_annotations: Path
    val_annotations: Path
    output_dir: Path
    min_train_annotations: int
    max_classes: int | None = None
    train_annotations_per_class: int | None = None
    val_annotations_per_class: int | None = None
    tracker_warmup_seconds: float = 1.0


def _open_manifest(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open(encoding="utf-8", newline="")


def load_manifest_rows(path: Path) -> tuple[str, list[ManifestRow]]:
    """Load only video/trajectory rows needed to plan the external-tracker subset."""

    with _open_manifest(path) as stream:
        header = stream.readline().strip()
        match = MANIFEST_HEADER.match(header)
        if match is None or match.group("dataset") != "egoexo4d":
            raise ValueError("manifest is not a Lab22 Ego-Exo4D release manifest")
        rows = []
        for raw in csv.DictReader(stream):
            if raw["part"] not in {"downscaled_takes/448", "take_trajectory"}:
                continue
            uid = raw["uid"].strip()
            if not uid:
                continue
            rows.append(
                ManifestRow(
                    path=raw["path"],
                    size=int(raw["size"]),
                    part=raw["part"],
                    uid=uid,
                    view=raw["view"],
                    file_type=raw["file_type"],
                )
            )
    return match.group("release"), rows


def _complete_groups(
    annotations: Path,
    mapping: dict[int, int],
    *,
    observation_seconds: float,
) -> tuple[int, list[AnticipationAnnotationGroup]]:
    segments = load_keystep_segments(
        annotations,
        label_mapping=mapping,
        skip_invalid=True,
    )
    windows = build_anticipation_windows(
        segments,
        observation_seconds=observation_seconds,
        horizons=REQUIRED_HORIZONS,
    )
    return len(segments), build_annotation_groups(windows)


def _manifest_availability(
    rows: list[ManifestRow],
    data_root: Path,
    takes_path: Path,
) -> tuple[set[str], dict[str, list[ManifestRow]], dict[str, tuple[str, str]]]:
    streams = load_take_streams(takes_path)
    rows_by_uid: dict[str, list[ManifestRow]] = defaultdict(list)
    paths_by_uid: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        rows_by_uid[row.uid].append(row)
        paths_by_uid[row.uid].add(row.path)

    eligible: set[str] = set()
    required_paths: dict[str, tuple[str, str]] = {}
    for uid, stream in streams.items():
        exo_path = str(stream.exo_video)
        calibration = stream.exo_calibration
        if calibration is None:
            continue
        calibration_path = str(calibration)
        required_paths[uid] = (exo_path, calibration_path)
        if {exo_path, calibration_path} <= paths_by_uid.get(uid, set()):
            eligible.add(uid)
    return eligible, rows_by_uid, required_paths


def _take_metadata(path: Path) -> dict[str, dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise TypeError("takes.json must contain a list")
    return {
        str(take["take_uid"]): take
        for take in payload
        if isinstance(take, dict) and isinstance(take.get("take_uid"), str)
    }


def _scenario_summary(
    groups: list[AnticipationAnnotationGroup],
) -> list[dict[str, int | str]]:
    takes: dict[str, set[str]] = defaultdict(set)
    annotations: Counter[str] = Counter()
    for group in groups:
        scenario = group.segment.scenario
        takes[scenario].add(group.segment.take_uid)
        annotations[scenario] += 1
    return [
        {
            "scenario": scenario,
            "takes": len(takes[scenario]),
            "annotations": annotations[scenario],
        }
        for scenario in sorted(annotations)
    ]


def _top_train_classes(
    train_counts: Counter[int],
    *,
    min_count: int,
    max_classes: int | None,
) -> set[int]:
    ranked = sorted(
        (step_id for step_id, count in train_counts.items() if count >= min_count),
        key=lambda step_id: (-train_counts[step_id], step_id),
    )
    if max_classes is not None:
        ranked = ranked[:max_classes]
    return set(ranked)


def _balanced_groups(
    groups: list[AnticipationAnnotationGroup],
    retained_step_ids: set[int],
    *,
    annotations_per_class: int | None,
    takes: dict[str, dict[str, object]],
) -> list[AnticipationAnnotationGroup]:
    eligible = [group for group in groups if group.segment.step_unique_id in retained_step_ids]
    if annotations_per_class is None:
        return eligible

    by_take: dict[str, dict[int, list[AnticipationAnnotationGroup]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for group in sorted(eligible, key=lambda item: annotation_key(item.segment)):
        by_take[group.segment.take_uid][group.segment.step_unique_id].append(group)

    available = Counter(group.segment.step_unique_id for group in eligible)
    remaining = {
        step_id: min(annotations_per_class, available[step_id]) for step_id in retained_step_ids
    }
    selected: list[AnticipationAnnotationGroup] = []
    selected_uids: set[str] = set()
    while any(remaining.values()):
        best_uid: str | None = None
        best_score: tuple[int, float, float] | None = None
        for uid, class_groups in by_take.items():
            if uid in selected_uids:
                continue
            gain = sum(
                min(len(items), remaining[step_id]) for step_id, items in class_groups.items()
            )
            if gain == 0:
                continue
            duration = float(takes.get(uid, {}).get("duration_sec", 0.0))
            if not math.isfinite(duration) or duration <= 0:
                duration = math.inf
            score = (gain, gain / duration, -duration)
            if (
                best_score is None
                or score > best_score
                or (score == best_score and best_uid is not None and uid < best_uid)
            ):
                best_uid = uid
                best_score = score
        if best_uid is None:
            raise RuntimeError("balanced metadata selection could not satisfy its class caps")

        selected_uids.add(best_uid)
        for step_id, items in sorted(by_take[best_uid].items()):
            count = min(len(items), remaining[step_id])
            selected.extend(items[:count])
            remaining[step_id] -= count

    return sorted(selected, key=lambda item: annotation_key(item.segment))


def _download_plan(
    selected_uids: set[str],
    rows_by_uid: dict[str, list[ManifestRow]],
    required_paths: dict[str, tuple[str, str]],
    data_root: Path,
) -> dict[str, object]:
    cli_rows = [
        row
        for uid in selected_uids
        for row in rows_by_uid[uid]
        if row.part == "take_trajectory"
        or (row.part == "downscaled_takes/448" and row.view == "exo")
    ]
    minimal_paths = {path for uid in selected_uids for path in required_paths[uid]}
    minimal_rows = [
        row for uid in selected_uids for row in rows_by_uid[uid] if row.path in minimal_paths
    ]

    def totals(plan_rows: list[ManifestRow]) -> dict[str, int | float]:
        present = [
            row
            for row in plan_rows
            if (data_root / row.path).is_file()
            and (data_root / row.path).stat().st_size == row.size
        ]
        missing_bytes = sum(row.size for row in plan_rows) - sum(row.size for row in present)
        return {
            "files": len(plan_rows),
            "total_gb": sum(row.size for row in plan_rows) / 1_000_000_000,
            "present_size_matched_files": len(present),
            "missing_files": len(plan_rows) - len(present),
            "missing_gb": missing_bytes / 1_000_000_000,
        }

    return {
        "lab22_exo_plus_trajectory": totals(cli_rows),
        "theoretical_best_exo_plus_calibration_only": totals(minimal_rows),
    }


def _write_class_stats(
    path: Path,
    available_train_counts: Counter[int],
    available_val_counts: Counter[int],
    selected_train_counts: Counter[int],
    selected_val_counts: Counter[int],
    retained_step_ids: set[int],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "step_unique_id",
                "available_train_annotations",
                "available_val_annotations",
                "selected_train_annotations",
                "selected_val_annotations",
                "retained_from_train",
            ),
        )
        writer.writeheader()
        for step_id in sorted(available_train_counts.keys() | available_val_counts.keys()):
            writer.writerow(
                {
                    "step_unique_id": step_id,
                    "available_train_annotations": available_train_counts[step_id],
                    "available_val_annotations": available_val_counts[step_id],
                    "selected_train_annotations": selected_train_counts[step_id],
                    "selected_val_annotations": selected_val_counts[step_id],
                    "retained_from_train": step_id in retained_step_ids,
                }
            )


def _write_annotation_selection(
    path: Path,
    groups: list[AnticipationAnnotationGroup],
    step_to_label: dict[int, int],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "annotation_key",
                "take_uid",
                "label_id",
                "step_unique_id",
                "step_name",
                "scenario",
                "start_time",
                "end_time",
            ),
        )
        writer.writeheader()
        for group in groups:
            segment = group.segment
            writer.writerow(
                {
                    "annotation_key": annotation_key(segment),
                    "take_uid": segment.take_uid,
                    "label_id": step_to_label[segment.step_unique_id],
                    "step_unique_id": segment.step_unique_id,
                    "step_name": segment.step_name,
                    "scenario": segment.scenario,
                    "start_time": segment.start_time,
                    "end_time": segment.end_time,
                }
            )


def _write_tracker_intervals(
    path: Path,
    groups_by_split: dict[str, list[AnticipationAnnotationGroup]],
    *,
    warmup_seconds: float,
) -> dict[str, dict[str, int | float]]:
    """Write merged past-only intervals so the tracker never scans unused video."""

    summaries: dict[str, dict[str, int | float]] = {}
    rows: list[dict[str, object]] = []
    for split, groups in groups_by_split.items():
        by_take: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
        for group in groups:
            start = max(0.0, min(window.observation_start for window in group.windows))
            end = max(window.observation_end for window in group.windows)
            by_take[group.segment.take_uid].append(
                (max(0.0, start - warmup_seconds), end, annotation_key(group.segment))
            )

        interval_count = 0
        duration_seconds = 0.0
        for take_uid, intervals in sorted(by_take.items()):
            merged: list[tuple[float, float, set[str]]] = []
            for start, end, key in sorted(intervals):
                if merged and start <= merged[-1][1] + 1e-9:
                    old_start, old_end, keys = merged[-1]
                    keys.add(key)
                    merged[-1] = (old_start, max(old_end, end), keys)
                else:
                    merged.append((start, end, {key}))
            for take_index, (start, end, keys) in enumerate(merged):
                rows.append(
                    {
                        "split": split,
                        "interval_id": f"{split}:{take_uid}:{take_index:04d}",
                        "take_uid": take_uid,
                        "start_time": f"{start:.6f}",
                        "end_time": f"{end:.6f}",
                        "annotation_count": len(keys),
                    }
                )
                interval_count += 1
                duration_seconds += end - start
        summaries[split] = {
            "intervals": interval_count,
            "tracker_hours_with_warmup": duration_seconds / 3600,
        }

    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "split",
                "interval_id",
                "take_uid",
                "start_time",
                "end_time",
                "annotation_count",
            ),
        )
        writer.writeheader()
        writer.writerows(rows)
    return summaries


def _write_balanced_mapping(
    source: Path,
    destination: Path,
    retained_step_ids: set[int],
    *,
    train_annotations: Path,
    min_train_annotations: int,
    max_classes: int | None,
) -> dict[int, int]:
    with source.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError("label mapping has no header")
        rows = [row for row in reader if int(row["step_unique_id"]) in retained_step_ids]
        fieldnames = tuple(reader.fieldnames)
    rows.sort(key=lambda row: int(row["step_unique_id"]))
    if len(rows) != len(retained_step_ids):
        raise ValueError("retained class is absent from the source label mapping")

    step_to_label: dict[int, int] = {}
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for label_id, row in enumerate(rows):
            step_id = int(row["step_unique_id"])
            step_to_label[step_id] = label_id
            row["label_id"] = str(label_id)
            if "candidate_label_id" in row:
                row["candidate_label_id"] = str(label_id)
            writer.writerow(row)

    metadata = {
        "source": "metadata_balanced_train_subset",
        "stage": "raw_candidate_pruning",
        "source_split": "train",
        "train_annotations": str(train_annotations),
        "train_annotations_sha256": file_sha256(train_annotations),
        "source_mapping_sha256": file_sha256(source),
        "mapping_sha256": file_sha256(destination),
        "min_count": min_train_annotations,
        "min_manifest_eligible_count": min_train_annotations,
        "max_classes": max_classes,
        "num_classes": len(rows),
        "label_order": "ascending step_unique_id",
    }
    destination.with_suffix(destination.suffix + ".metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return step_to_label


def select_external_tracker_takes(inputs: SelectionInputs) -> dict[str, object]:
    if inputs.min_train_annotations < 1:
        raise ValueError("min_train_annotations must be positive")
    if not math.isfinite(inputs.tracker_warmup_seconds) or inputs.tracker_warmup_seconds < 0:
        raise ValueError("tracker_warmup_seconds must be finite and non-negative")
    for name, value in (
        ("max_classes", inputs.max_classes),
        ("train_annotations_per_class", inputs.train_annotations_per_class),
        ("val_annotations_per_class", inputs.val_annotations_per_class),
    ):
        if value is not None and value < 1:
            raise ValueError(f"{name} must be positive when provided")
    if (
        inputs.train_annotations_per_class is not None
        and inputs.train_annotations_per_class > inputs.min_train_annotations
    ):
        raise ValueError("train_annotations_per_class cannot exceed min_train_annotations")
    takes_path = inputs.data_root / "takes.json"
    mapping = load_label_mapping(inputs.label_mapping)
    config = SkeletonFutureConfig(num_classes=len(mapping))
    release, manifest_rows = load_manifest_rows(inputs.manifest)
    eligible_uids, rows_by_uid, required_paths = _manifest_availability(
        manifest_rows,
        inputs.data_root,
        takes_path,
    )

    raw_train_segments, train_groups = _complete_groups(
        inputs.train_annotations,
        mapping,
        observation_seconds=config.observation_frames / config.fps,
    )
    raw_val_segments, val_groups = _complete_groups(
        inputs.val_annotations,
        mapping,
        observation_seconds=config.observation_frames / config.fps,
    )
    train_available = [group for group in train_groups if group.segment.take_uid in eligible_uids]
    val_available = [group for group in val_groups if group.segment.take_uid in eligible_uids]
    available_train_counts = Counter(group.segment.step_unique_id for group in train_available)
    available_val_counts = Counter(group.segment.step_unique_id for group in val_available)
    retained_step_ids = _top_train_classes(
        available_train_counts,
        min_count=inputs.min_train_annotations,
        max_classes=inputs.max_classes,
    )
    if not retained_step_ids:
        raise ValueError("no train class satisfies the metadata selection rules")
    takes = _take_metadata(takes_path)
    train_selected = _balanced_groups(
        train_available,
        retained_step_ids,
        annotations_per_class=inputs.train_annotations_per_class,
        takes=takes,
    )
    val_selected = _balanced_groups(
        val_available,
        retained_step_ids,
        annotations_per_class=inputs.val_annotations_per_class,
        takes=takes,
    )
    selected_train_uids = {group.segment.take_uid for group in train_selected}
    selected_val_uids = {group.segment.take_uid for group in val_selected}
    overlapping_uids = selected_train_uids & selected_val_uids
    if overlapping_uids:
        raise ValueError(f"train and validation take sets overlap: {sorted(overlapping_uids)[:5]}")
    selected_uids = selected_train_uids | selected_val_uids
    selected_train_counts = Counter(group.segment.step_unique_id for group in train_selected)
    selected_val_counts = Counter(group.segment.step_unique_id for group in val_selected)

    inputs.output_dir.mkdir(parents=True, exist_ok=True)
    balanced_mapping = inputs.output_dir / "external_tracker_label_mapping.csv"
    step_to_label = _write_balanced_mapping(
        inputs.label_mapping,
        balanced_mapping,
        retained_step_ids,
        train_annotations=inputs.train_annotations,
        min_train_annotations=inputs.min_train_annotations,
        max_classes=inputs.max_classes,
    )
    train_output = inputs.output_dir / "external_tracker_train_take_uids.txt"
    val_output = inputs.output_dir / "external_tracker_val_take_uids.txt"
    train_output.write_text("\n".join(sorted(selected_train_uids)) + "\n", encoding="utf-8")
    val_output.write_text("\n".join(sorted(selected_val_uids)) + "\n", encoding="utf-8")
    exact_paths = sorted(path for uid in selected_uids for path in required_paths[uid])
    exact_paths_output = inputs.output_dir / "external_tracker_exact_paths.txt"
    exact_paths_output.write_text("\n".join(exact_paths) + "\n", encoding="utf-8")
    train_annotations_output = inputs.output_dir / "external_tracker_train_annotations.csv"
    val_annotations_output = inputs.output_dir / "external_tracker_val_annotations.csv"
    _write_annotation_selection(train_annotations_output, train_selected, step_to_label)
    _write_annotation_selection(val_annotations_output, val_selected, step_to_label)
    selected_train_keys = {annotation_key(group.segment) for group in train_selected}
    selected_val_keys = {annotation_key(group.segment) for group in val_selected}
    train_reserve = [
        group
        for group in train_available
        if group.segment.step_unique_id in retained_step_ids
        and annotation_key(group.segment) not in selected_train_keys
    ]
    val_reserve = [
        group
        for group in val_available
        if group.segment.step_unique_id in retained_step_ids
        and annotation_key(group.segment) not in selected_val_keys
    ]
    train_reserve_output = inputs.output_dir / "external_tracker_train_reserve.csv"
    val_reserve_output = inputs.output_dir / "external_tracker_val_reserve.csv"
    _write_annotation_selection(train_reserve_output, train_reserve, step_to_label)
    _write_annotation_selection(val_reserve_output, val_reserve, step_to_label)
    tracker_intervals_output = inputs.output_dir / "external_tracker_intervals.csv"
    interval_summary = _write_tracker_intervals(
        tracker_intervals_output,
        {"train": train_selected, "val": val_selected},
        warmup_seconds=inputs.tracker_warmup_seconds,
    )
    class_stats = inputs.output_dir / "external_tracker_class_stats.csv"
    _write_class_stats(
        class_stats,
        available_train_counts,
        available_val_counts,
        selected_train_counts,
        selected_val_counts,
        retained_step_ids,
    )

    duration_seconds = sum(
        float(takes[uid].get("duration_sec", 0.0)) for uid in selected_uids if uid in takes
    )
    if not math.isfinite(duration_seconds):
        raise ValueError("take durations must be finite")
    report: dict[str, object] = {
        "selection": "external_tracker_metadata_balanced_v2",
        "lab22_release": release,
        "rules": {
            "candidate_vocabulary_source": "train_only_label_mapping",
            "min_train_annotations": inputs.min_train_annotations,
            "max_classes_ranked_by_train_annotations": inputs.max_classes,
            "train_annotations_per_class": inputs.train_annotations_per_class,
            "val_annotations_per_class_cap": inputs.val_annotations_per_class,
            "take_selection": "greedy maximum remaining label coverage, then shortest duration",
            "required_horizons": list(REQUIRED_HORIZONS),
            "observation_seconds": config.observation_frames / config.fps,
            "tracker_warmup_seconds": inputs.tracker_warmup_seconds,
            "requires_lab22_best_exo_448": True,
            "requires_lab22_gopro_calibration": True,
            "validation_may_not_change_vocabulary": True,
        },
        "candidate_mapping_classes": len(mapping),
        "retained_train_classes": len(retained_step_ids),
        "validation_classes_present": len(selected_val_counts),
        "validation_classes_with_at_least_2_annotations": sum(
            available_val_counts[step_id] >= 2 for step_id in retained_step_ids
        ),
        "validation_classes_with_at_least_5_annotations": sum(
            available_val_counts[step_id] >= 5 for step_id in retained_step_ids
        ),
        "label_mapping": str(balanced_mapping),
        "train": {
            "mapped_segments": raw_train_segments,
            "complete_four_horizon_annotations": len(train_groups),
            "manifest_eligible_annotations": len(train_available),
            "selected_annotations": len(train_selected),
            "selected_four_horizon_windows": 4 * len(train_selected),
            "selected_takes": len(selected_train_uids),
            "scenarios": _scenario_summary(train_selected),
            "uid_file": str(train_output),
            "annotation_file": str(train_annotations_output),
            "reserve_annotations": len(train_reserve),
            "reserve_file": str(train_reserve_output),
            **interval_summary["train"],
        },
        "val": {
            "mapped_segments": raw_val_segments,
            "complete_four_horizon_annotations": len(val_groups),
            "manifest_eligible_annotations": len(val_available),
            "selected_annotations": len(val_selected),
            "selected_four_horizon_windows": 4 * len(val_selected),
            "selected_takes": len(selected_val_uids),
            "scenarios": _scenario_summary(val_selected),
            "uid_file": str(val_output),
            "annotation_file": str(val_annotations_output),
            "reserve_annotations": len(val_reserve),
            "reserve_file": str(val_reserve_output),
            **interval_summary["val"],
        },
        "selected_unique_takes": len(selected_uids),
        "selected_video_hours": duration_seconds / 3600,
        "exact_paths": str(exact_paths_output),
        "tracker_intervals": str(tracker_intervals_output),
        "download_plan": _download_plan(
            selected_uids,
            rows_by_uid,
            required_paths,
            inputs.data_root,
        ),
        "class_stats": str(class_stats),
    }
    report_path = inputs.output_dir / "external_tracker_selection.json"
    report["report"] = str(report_path)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select Lab22 Ego-Exo4D v2 Keystep takes for an external 2D tracker. "
            "This command reads metadata only and never downloads data."
        )
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--label-mapping", type=Path, required=True)
    parser.add_argument("--train-annotations", type=Path)
    parser.add_argument("--val-annotations", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/lab22_external_tracker"),
    )
    parser.add_argument("--min-train-annotations", type=int, default=30)
    parser.add_argument("--max-classes", type=int, default=100)
    parser.add_argument("--train-annotations-per-class", type=int, default=30)
    parser.add_argument("--val-annotations-per-class", type=int, default=10)
    parser.add_argument("--tracker-warmup-seconds", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root.expanduser().resolve()
    report = select_external_tracker_takes(
        SelectionInputs(
            data_root=data_root,
            manifest=(args.manifest or data_root / ".lab22/manifest.csv.gz").resolve(),
            label_mapping=args.label_mapping.expanduser().resolve(),
            train_annotations=(
                args.train_annotations or data_root / "annotations/keystep_train.json"
            ).resolve(),
            val_annotations=(
                args.val_annotations or data_root / "annotations/keystep_val.json"
            ).resolve(),
            output_dir=args.output_dir.expanduser().resolve(),
            min_train_annotations=args.min_train_annotations,
            max_classes=args.max_classes,
            train_annotations_per_class=args.train_annotations_per_class,
            val_annotations_per_class=args.val_annotations_per_class,
            tracker_warmup_seconds=args.tracker_warmup_seconds,
        )
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
