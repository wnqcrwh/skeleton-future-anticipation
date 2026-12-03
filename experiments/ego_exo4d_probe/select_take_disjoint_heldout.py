from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from experiments.ego_exo4d_probe.select_external_tracker_takes import (
    _complete_groups,
    _download_plan,
    _manifest_availability,
    _scenario_summary,
    _take_metadata,
    _write_tracker_intervals,
    load_manifest_rows,
)
from skeleton_future_anticipation.config import SkeletonFutureConfig
from skeleton_future_anticipation.ego_exo4d import (
    REQUIRED_HORIZONS,
    AnticipationAnnotationGroup,
    annotation_key,
    file_sha256,
    load_label_mapping,
)


@dataclass(frozen=True)
class HeldoutInputs:
    data_root: Path
    manifest: Path
    label_mapping: Path
    train_annotations: Path
    val_annotations: Path
    train_usable_manifest: Path
    val_usable_manifest: Path
    output_dir: Path
    annotations_per_class: int = 12
    min_annotations_per_class: int = 3
    tracker_warmup_seconds: float = 1.0


def _manifest_take_uids(path: Path) -> set[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("entries") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise TypeError(f"usable manifest has no entries list: {path}")
    uids = {entry.get("take_uid") for entry in entries if isinstance(entry, dict)}
    if None in uids or not all(isinstance(uid, str) and uid for uid in uids):
        raise ValueError(f"usable manifest has an invalid take_uid: {path}")
    return uids


def _deduplicate_groups(
    groups: list[AnticipationAnnotationGroup],
) -> list[AnticipationAnnotationGroup]:
    return list(
        {
            annotation_key(group.segment): group
            for group in sorted(groups, key=lambda item: annotation_key(item.segment))
        }.values()
    )


def _greedy_take_cover(
    groups: list[AnticipationAnnotationGroup],
    deficits: Counter[int],
    takes: dict[str, dict[str, object]],
) -> set[str]:
    by_take: dict[str, list[AnticipationAnnotationGroup]] = defaultdict(list)
    for group in groups:
        by_take[group.segment.take_uid].append(group)

    selected: set[str] = set()
    while any(deficits.values()):
        best_uid: str | None = None
        best_score: tuple[int, int, float, float] | None = None
        for uid, take_groups in by_take.items():
            if uid in selected:
                continue
            counts = Counter(group.segment.step_unique_id for group in take_groups)
            gain = sum(min(deficits[step_id], count) for step_id, count in counts.items())
            if gain == 0:
                continue
            class_gain = sum(deficits[step_id] > 0 for step_id in counts)
            duration = float(takes.get(uid, {}).get("duration_sec", 0.0))
            if not math.isfinite(duration) or duration <= 0:
                duration = math.inf
            score = (gain, class_gain, gain / duration, -duration)
            if (
                best_score is None
                or score > best_score
                or (score == best_score and best_uid is not None and uid < best_uid)
            ):
                best_uid = uid
                best_score = score
        if best_uid is None:
            break
        selected.add(best_uid)
        for group in by_take[best_uid]:
            step_id = group.segment.step_unique_id
            deficits[step_id] = max(0, deficits[step_id] - 1)
    return selected


def _balanced_annotation_cap(
    groups: list[AnticipationAnnotationGroup],
    source_by_take: dict[str, str],
    *,
    retained_step_ids: set[int],
    cap: int,
) -> list[AnticipationAnnotationGroup]:
    by_step_take: dict[int, dict[str, list[AnticipationAnnotationGroup]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for group in groups:
        step_id = group.segment.step_unique_id
        if step_id in retained_step_ids:
            by_step_take[step_id][group.segment.take_uid].append(group)

    selected: list[AnticipationAnnotationGroup] = []
    for step_id in sorted(retained_step_ids):
        by_take = by_step_take[step_id]
        for items in by_take.values():
            items.sort(key=lambda item: annotation_key(item.segment))
        take_order = sorted(
            by_take,
            key=lambda uid: (0 if source_by_take[uid] == "val" else 1, uid),
        )
        class_selected: list[AnticipationAnnotationGroup] = []
        while take_order and len(class_selected) < cap:
            next_round: list[str] = []
            for uid in take_order:
                if len(class_selected) == cap:
                    break
                class_selected.append(by_take[uid].pop(0))
                if by_take[uid]:
                    next_round.append(uid)
            take_order = next_round
        selected.extend(class_selected)
    return sorted(selected, key=lambda item: annotation_key(item.segment))


def _write_annotations_csv(
    path: Path,
    groups: list[AnticipationAnnotationGroup],
    mapping: dict[int, int],
    source_by_take: dict[str, str],
) -> None:
    fields = (
        "annotation_key",
        "source_split",
        "take_uid",
        "label_id",
        "step_unique_id",
        "step_name",
        "scenario",
        "start_time",
        "end_time",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for group in groups:
            segment = group.segment
            writer.writerow(
                {
                    "annotation_key": annotation_key(segment),
                    "source_split": source_by_take[segment.take_uid],
                    "take_uid": segment.take_uid,
                    "label_id": mapping[segment.step_unique_id],
                    "step_unique_id": segment.step_unique_id,
                    "step_name": segment.step_name,
                    "scenario": segment.scenario,
                    "start_time": segment.start_time,
                    "end_time": segment.end_time,
                }
            )


def _write_annotations_json(
    path: Path,
    groups: list[AnticipationAnnotationGroup],
) -> None:
    path.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "take_uid": group.segment.take_uid,
                        "take_name": group.segment.take_name,
                        "scenario_name": group.segment.scenario,
                        "start_time": group.segment.start_time,
                        "end_time": group.segment.end_time,
                        "step_unique_id": group.segment.step_unique_id,
                        "step_name": group.segment.step_name,
                    }
                    for group in groups
                ]
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def select_take_disjoint_heldout(inputs: HeldoutInputs) -> dict[str, object]:
    if inputs.annotations_per_class < 1:
        raise ValueError("annotations_per_class must be positive")
    if not 1 <= inputs.min_annotations_per_class <= inputs.annotations_per_class:
        raise ValueError("min_annotations_per_class must be between 1 and the class cap")
    if not math.isfinite(inputs.tracker_warmup_seconds) or inputs.tracker_warmup_seconds < 0:
        raise ValueError("tracker_warmup_seconds must be finite and non-negative")

    mapping = load_label_mapping(inputs.label_mapping)
    retained_step_ids = set(mapping)
    config = SkeletonFutureConfig(num_classes=len(mapping))
    takes_path = inputs.data_root / "takes.json"
    takes = _take_metadata(takes_path)
    release, manifest_rows = load_manifest_rows(inputs.manifest)
    eligible_uids, rows_by_uid, required_paths = _manifest_availability(
        manifest_rows, inputs.data_root, takes_path
    )
    excluded_train_uids = _manifest_take_uids(inputs.train_usable_manifest)
    excluded_val_uids = _manifest_take_uids(inputs.val_usable_manifest)
    excluded_uids = excluded_train_uids | excluded_val_uids

    observation_seconds = config.observation_frames / config.fps
    _, train_groups = _complete_groups(
        inputs.train_annotations, mapping, observation_seconds=observation_seconds
    )
    _, val_groups = _complete_groups(
        inputs.val_annotations, mapping, observation_seconds=observation_seconds
    )
    train_candidates = _deduplicate_groups(
        [
            group
            for group in train_groups
            if group.segment.take_uid in eligible_uids
            and group.segment.take_uid not in excluded_uids
        ]
    )
    val_candidates = _deduplicate_groups(
        [
            group
            for group in val_groups
            if group.segment.take_uid in eligible_uids
            and group.segment.take_uid not in excluded_uids
        ]
    )
    train_candidate_uids = {group.segment.take_uid for group in train_candidates}
    val_candidate_uids = {group.segment.take_uid for group in val_candidates}
    if train_candidate_uids & val_candidate_uids:
        raise ValueError("official train and val candidate takes overlap")

    available_counts = Counter(
        group.segment.step_unique_id for group in train_candidates + val_candidates
    )
    shortages = {
        step_id: available_counts[step_id]
        for step_id in sorted(retained_step_ids)
        if available_counts[step_id] < inputs.min_annotations_per_class
    }
    if shortages:
        raise ValueError(f"held-out pool cannot cover every class: {shortages}")

    deficits = Counter({step_id: inputs.annotations_per_class for step_id in retained_step_ids})
    selected_val_uids = _greedy_take_cover(val_candidates, deficits, takes)
    selected_train_uids = _greedy_take_cover(train_candidates, deficits, takes)
    selected_uids = selected_val_uids | selected_train_uids
    if selected_uids & excluded_uids:
        raise AssertionError("held-out selection overlaps current train/validation takes")

    source_by_take = {uid: "val" for uid in selected_val_uids} | {
        uid: "train" for uid in selected_train_uids
    }
    selected_pool = [
        group
        for group in val_candidates + train_candidates
        if group.segment.take_uid in selected_uids
    ]
    selected = _balanced_annotation_cap(
        selected_pool,
        source_by_take,
        retained_step_ids=retained_step_ids,
        cap=inputs.annotations_per_class,
    )
    selected_counts = Counter(group.segment.step_unique_id for group in selected)
    selected_shortages = {
        step_id: selected_counts[step_id]
        for step_id in sorted(retained_step_ids)
        if selected_counts[step_id] < inputs.min_annotations_per_class
    }
    if selected_shortages:
        raise AssertionError(f"selected held-out set lost class coverage: {selected_shortages}")

    inputs.output_dir.mkdir(parents=True, exist_ok=True)
    uid_path = inputs.output_dir / "heldout_take_uids.txt"
    exact_paths_path = inputs.output_dir / "heldout_exact_paths.txt"
    annotations_csv_path = inputs.output_dir / "heldout_annotations.csv"
    annotations_json_path = inputs.output_dir / "heldout_annotations.json"
    intervals_path = inputs.output_dir / "heldout_tracker_intervals.csv"
    class_stats_path = inputs.output_dir / "heldout_class_stats.csv"
    report_path = inputs.output_dir / "heldout_selection.json"

    uid_path.write_text("\n".join(sorted(selected_uids)) + "\n", encoding="utf-8")
    exact_paths = sorted(path for uid in selected_uids for path in required_paths[uid])
    exact_paths_path.write_text("\n".join(exact_paths) + "\n", encoding="utf-8")
    _write_annotations_csv(annotations_csv_path, selected, mapping, source_by_take)
    _write_annotations_json(annotations_json_path, selected)
    interval_summary = _write_tracker_intervals(
        intervals_path,
        {"heldout": selected},
        warmup_seconds=inputs.tracker_warmup_seconds,
    )["heldout"]

    train_available_counts = Counter(group.segment.step_unique_id for group in train_candidates)
    val_available_counts = Counter(group.segment.step_unique_id for group in val_candidates)
    with class_stats_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "label_id",
                "step_unique_id",
                "available_train_annotations",
                "available_val_annotations",
                "selected_annotations",
            ),
        )
        writer.writeheader()
        for step_id in sorted(retained_step_ids, key=mapping.get):
            writer.writerow(
                {
                    "label_id": mapping[step_id],
                    "step_unique_id": step_id,
                    "available_train_annotations": train_available_counts[step_id],
                    "available_val_annotations": val_available_counts[step_id],
                    "selected_annotations": selected_counts[step_id],
                }
            )

    selected_values = sorted(selected_counts.values())
    report: dict[str, object] = {
        "selection": "take_disjoint_heldout_v1",
        "name": "frozen take-disjoint held-out evaluation set",
        "lab22_release": release,
        "rules": {
            "priority": "unused official val takes, then unused official train takes",
            "annotations_per_class_cap": inputs.annotations_per_class,
            "min_annotations_per_class": inputs.min_annotations_per_class,
            "take_selection": "greedy maximum remaining class coverage, then shortest duration",
            "annotation_selection": "round-robin distinct takes before repeated take annotations",
            "required_horizons": list(REQUIRED_HORIZONS),
            "observation_seconds": observation_seconds,
            "tracker_warmup_seconds": inputs.tracker_warmup_seconds,
        },
        "provenance": {
            "label_mapping": str(inputs.label_mapping),
            "label_mapping_sha256": file_sha256(inputs.label_mapping),
            "train_annotations_sha256": file_sha256(inputs.train_annotations),
            "val_annotations_sha256": file_sha256(inputs.val_annotations),
            "train_usable_manifest_sha256": file_sha256(inputs.train_usable_manifest),
            "val_usable_manifest_sha256": file_sha256(inputs.val_usable_manifest),
            "takes_sha256": file_sha256(takes_path),
            "manifest_sha256": file_sha256(inputs.manifest),
        },
        "excluded_current_takes": {
            "train": len(excluded_train_uids),
            "val": len(excluded_val_uids),
            "union": len(excluded_uids),
        },
        "candidate_pool": {
            "train_annotations": len(train_candidates),
            "train_takes": len(train_candidate_uids),
            "val_annotations": len(val_candidates),
            "val_takes": len(val_candidate_uids),
            "classes": len(available_counts),
        },
        "selected": {
            "annotations": len(selected),
            "classes": len(selected_counts),
            "takes": len(selected_uids),
            "official_val_takes": len(selected_val_uids),
            "official_train_takes": len(selected_train_uids),
            "min_annotations_per_class": selected_values[0],
            "median_annotations_per_class": selected_values[len(selected_values) // 2],
            "max_annotations_per_class": selected_values[-1],
            "scenarios": _scenario_summary(selected),
            **interval_summary,
        },
        "overlap": {
            "with_current_train_takes": len(selected_uids & excluded_train_uids),
            "with_current_val_takes": len(selected_uids & excluded_val_uids),
        },
        "outputs": {
            "take_uids": str(uid_path),
            "exact_paths": str(exact_paths_path),
            "annotations_csv": str(annotations_csv_path),
            "annotations_json": str(annotations_json_path),
            "tracker_intervals": str(intervals_path),
            "class_stats": str(class_stats_path),
        },
        "download_plan": _download_plan(
            selected_uids, rows_by_uid, required_paths, inputs.data_root
        ),
    }
    report["report"] = str(report_path)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze a labelled Ego-Exo4D held-out set whose takes do not occur in the "
            "current train or validation manifests. This command reads metadata only."
        )
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--label-mapping", type=Path, required=True)
    parser.add_argument("--train-annotations", type=Path)
    parser.add_argument("--val-annotations", type=Path)
    parser.add_argument("--train-usable-manifest", type=Path, required=True)
    parser.add_argument("--val-usable-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--annotations-per-class", type=int, default=12)
    parser.add_argument("--min-annotations-per-class", type=int, default=3)
    parser.add_argument("--tracker-warmup-seconds", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root.expanduser().resolve()
    report = select_take_disjoint_heldout(
        HeldoutInputs(
            data_root=data_root,
            manifest=(args.manifest or data_root / ".lab22/manifest.csv.gz").expanduser().resolve(),
            label_mapping=args.label_mapping.expanduser().resolve(),
            train_annotations=(
                args.train_annotations or data_root / "annotations/keystep_train.json"
            )
            .expanduser()
            .resolve(),
            val_annotations=(args.val_annotations or data_root / "annotations/keystep_val.json")
            .expanduser()
            .resolve(),
            train_usable_manifest=args.train_usable_manifest.expanduser().resolve(),
            val_usable_manifest=args.val_usable_manifest.expanduser().resolve(),
            output_dir=args.output_dir.expanduser().resolve(),
            annotations_per_class=args.annotations_per_class,
            min_annotations_per_class=args.min_annotations_per_class,
            tracker_warmup_seconds=args.tracker_warmup_seconds,
        )
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
