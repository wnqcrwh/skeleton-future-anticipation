from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from skeleton_future_anticipation.ego_exo4d import file_sha256, load_take_streams

MANIFEST_HEADER = re.compile(r"^# vizo-manifest format=\d+ dataset=egoexo4d release=(\S+)")
ANNOTATION_FIELDS = (
    "annotation_key",
    "take_uid",
    "label_id",
    "step_unique_id",
    "step_name",
    "scenario",
    "start_time",
    "end_time",
)


def _read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not required <= set(reader.fieldnames):
            raise ValueError(f"invalid CSV header: {path}")
        return list(reader)


def _is_usable(row: dict[str, str]) -> bool:
    return row["usable"].strip().lower() in {"1", "true", "yes"}


def _spread_rows(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    """Choose deterministic, temporally spread annotations from one take."""

    if count <= 0:
        return []
    ordered = sorted(
        rows,
        key=lambda row: (float(row["start_time"]), row["annotation_key"]),
    )
    if count >= len(ordered):
        return ordered
    if count == 1:
        return [ordered[len(ordered) // 2]]
    indices = [round(index * (len(ordered) - 1) / (count - 1)) for index in range(count)]
    return [ordered[index] for index in indices]


def _rank_recoverable_step_ids(
    step_ids: set[int],
    *,
    passed: Counter[int],
    reserve_counts: Counter[int],
    validation_counts: Counter[int],
    target_per_class: int,
    min_current_usable: int,
    expected_pass_rate: float,
    max_classes: int | None,
) -> tuple[list[int], list[int]]:
    recoverable = []
    dropped = []
    for step_id in step_ids:
        deficit = max(0, target_per_class - passed[step_id])
        quota = math.ceil(deficit / expected_pass_rate) if deficit else 0
        if passed[step_id] >= min_current_usable and reserve_counts[step_id] >= quota:
            recoverable.append(step_id)
        else:
            dropped.append(step_id)
    recoverable.sort(key=lambda step_id: (-passed[step_id], -validation_counts[step_id], step_id))
    if max_classes is not None:
        dropped.extend(recoverable[max_classes:])
        recoverable = recoverable[:max_classes]
    return recoverable, sorted(dropped)


def _choose_refill_annotations(
    candidates: dict[int, list[dict[str, str]]],
    quotas: dict[int, int],
    existing_takes: set[str],
) -> tuple[list[dict[str, str]], dict[int, int]]:
    by_take: dict[str, dict[int, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for step_id, rows in candidates.items():
        for row in sorted(rows, key=lambda item: item["annotation_key"]):
            by_take[row["take_uid"]][step_id].append(row)

    remaining = dict(quotas)
    chosen: list[dict[str, str]] = []
    unused_takes = set(by_take)
    for existing_only in (True, False):
        while any(remaining.values()):
            best_uid: str | None = None
            best_score = (0, 0)
            for take_uid in sorted(unused_takes):
                if (take_uid in existing_takes) != existing_only:
                    continue
                gain_by_step = {
                    step_id: min(len(rows), remaining.get(step_id, 0))
                    for step_id, rows in by_take[take_uid].items()
                }
                score = (
                    sum(gain_by_step.values()),
                    sum(value > 0 for value in gain_by_step.values()),
                )
                if score > best_score:
                    best_uid = take_uid
                    best_score = score
            if best_uid is None:
                break
            unused_takes.remove(best_uid)
            for step_id, rows in sorted(by_take[best_uid].items()):
                count = min(len(rows), remaining.get(step_id, 0))
                chosen.extend(_spread_rows(rows, count))
                remaining[step_id] -= count
    return chosen, remaining


def _available_manifest_paths(path: Path) -> set[str]:
    def read(stream) -> set[str]:
        if MANIFEST_HEADER.match(stream.readline().strip()) is None:
            raise ValueError("manifest is not a Lab22 Ego-Exo4D release manifest")
        return {row["path"] for row in csv.DictReader(stream)}

    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            return read(stream)
    with path.open("r", encoding="utf-8", newline="") as stream:
        return read(stream)


def _required_paths(data_root: Path, manifest: Path, take_uids: set[str]) -> list[str]:
    streams = load_take_streams(data_root / "takes.json")
    available = _available_manifest_paths(manifest)
    paths: set[str] = set()
    for take_uid in sorted(take_uids):
        stream = streams.get(take_uid)
        if stream is None or stream.exo_calibration is None:
            raise ValueError(f"reserve take has no exo stream/calibration: {take_uid}")
        required = {str(stream.exo_video), str(stream.exo_calibration)}
        if not required <= available:
            raise ValueError(f"reserve take paths are absent from the Lab22 manifest: {take_uid}")
        paths.update(required)
    return sorted(paths)


def _write_target_candidate_mapping(source: Path, output: Path, step_ids: set[int]) -> None:
    rows = _read_csv(source, {"step_unique_id", "label_id"})
    by_step = {int(row["step_unique_id"]): row for row in rows}
    missing = step_ids - set(by_step)
    if missing:
        raise ValueError(f"target classes are absent from candidate mapping: {sorted(missing)}")

    selected = []
    for label_id, step_id in enumerate(sorted(step_ids)):
        row = dict(by_step[step_id])
        row["label_id"] = str(label_id)
        if "candidate_label_id" in row:
            row["candidate_label_id"] = str(label_id)
        selected.append(row)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(selected)

    metadata_path = source.with_suffix(source.suffix + ".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        metadata.get("stage") != "raw_candidate_pruning"
        or metadata.get("source_split") != "train"
        or metadata.get("mapping_sha256") != file_sha256(source)
    ):
        raise ValueError("candidate mapping provenance is invalid")
    metadata.update(
        {
            "source": "tracker_refill_target_pruning",
            "source_mapping_sha256": file_sha256(source),
            "mapping_sha256": file_sha256(output),
            "max_classes": len(selected),
            "num_classes": len(selected),
            "label_order": "ascending step_unique_id",
        }
    )
    output.with_suffix(output.suffix + ".metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _write_intervals(
    path: Path,
    chosen: list[dict[str, str]],
    existing_intervals: Path,
    *,
    observation_seconds: float,
    warmup_seconds: float,
) -> None:
    take_uids = {row["take_uid"] for row in chosen}
    existing = _read_csv(
        existing_intervals,
        {"split", "take_uid", "start_time", "end_time"},
    )
    intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in existing:
        if row["take_uid"] in take_uids:
            intervals[row["take_uid"]].append((float(row["start_time"]), float(row["end_time"])))
    for row in chosen:
        action_start = float(row["start_time"])
        intervals[row["take_uid"]].append(
            (
                max(0.0, action_start - 4.0 - observation_seconds - warmup_seconds),
                action_start - 0.5,
            )
        )

    output = []
    for take_uid, raw in sorted(intervals.items()):
        merged: list[list[float]] = []
        for start, end in sorted(raw):
            if not all(math.isfinite(value) for value in (start, end)) or not 0 <= start < end:
                raise ValueError(f"invalid refill interval for {take_uid}")
            if merged and start <= merged[-1][1] + 1e-9:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        for index, (start, end) in enumerate(merged):
            output.append(
                {
                    "split": "train",
                    "interval_id": f"refill:{take_uid}:{index:04d}",
                    "take_uid": take_uid,
                    "start_time": f"{start:.6f}",
                    "end_time": f"{end:.6f}",
                    "annotation_count": sum(row["take_uid"] == take_uid for row in chosen),
                }
            )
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
        writer.writerows(output)


def plan_refill(args: argparse.Namespace) -> dict[str, object]:
    if args.target_per_class < 1:
        raise ValueError("target-per-class must be positive")
    if args.max_classes is not None and args.max_classes < 1:
        raise ValueError("max-classes must be positive")
    if args.min_current_usable < 0:
        raise ValueError("min-current-usable must be non-negative")
    if min(args.observation_seconds, args.warmup_seconds) < 0:
        raise ValueError("observation and warmup seconds must be non-negative")
    selected = _read_csv(args.selected_annotations, set(ANNOTATION_FIELDS))
    reserve = _read_csv(args.reserve_annotations, set(ANNOTATION_FIELDS))
    audit = _read_csv(
        args.qc_audit,
        {"annotation_key", "step_unique_id", "usable", "reason"},
    )
    validation = (
        _read_csv(args.validation_annotations, set(ANNOTATION_FIELDS))
        if args.validation_annotations is not None
        else []
    )
    selected_step_ids = {int(row["step_unique_id"]) for row in selected}
    selected_keys = {row["annotation_key"] for row in selected}
    usable_keys = {row["annotation_key"] for row in audit if _is_usable(row)}
    passed = Counter(
        int(row["step_unique_id"])
        for row in audit
        if _is_usable(row) and int(row["step_unique_id"]) in selected_step_ids
    )
    validation_counts = Counter(int(row["step_unique_id"]) for row in validation)
    observed = [row for row in audit if row["annotation_key"] in selected_keys]
    observed_pass_rate = (
        sum(_is_usable(row) for row in observed) / len(observed) if observed else 0.0
    )
    expected_pass_rate = (
        args.expected_pass_rate if args.expected_pass_rate is not None else observed_pass_rate
    )
    if not math.isfinite(expected_pass_rate) or not 0 < expected_pass_rate <= 1:
        raise ValueError("expected-pass-rate must be in (0,1]")

    reserve_counts = Counter(
        int(row["step_unique_id"]) for row in reserve if row["annotation_key"] not in usable_keys
    )
    ranked_step_ids, dropped_step_ids = _rank_recoverable_step_ids(
        selected_step_ids,
        passed=passed,
        reserve_counts=reserve_counts,
        validation_counts=validation_counts,
        target_per_class=args.target_per_class,
        min_current_usable=args.min_current_usable,
        expected_pass_rate=expected_pass_rate,
        max_classes=args.max_classes,
    )
    step_ids = set(ranked_step_ids)
    if not step_ids:
        raise ValueError("no class satisfies the refill recovery rules")

    deficits = {step_id: max(0, args.target_per_class - passed[step_id]) for step_id in step_ids}
    refill_quotas = {
        step_id: math.ceil(deficit / expected_pass_rate) if deficit else 0
        for step_id, deficit in deficits.items()
    }
    downloaded_takes = {row["take_uid"] for row in selected}
    candidates: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in reserve:
        step_id = int(row["step_unique_id"])
        if step_id in step_ids and row["annotation_key"] not in usable_keys:
            candidates[step_id].append(row)
    chosen, shortages_remaining = _choose_refill_annotations(
        candidates, refill_quotas, downloaded_takes
    )
    shortages = {step_id: count for step_id, count in shortages_remaining.items() if count > 0}
    if shortages:
        raise ValueError(f"reserve cannot restore target counts: {shortages}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    annotations_path = args.output_dir / "refill_annotations.csv"
    with annotations_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=ANNOTATION_FIELDS)
        writer.writeheader()
        writer.writerows(chosen)
    take_uids = {row["take_uid"] for row in chosen}
    exact_paths = _required_paths(args.data_root, args.manifest, take_uids)
    exact_paths_path = args.output_dir / "refill_exact_paths.txt"
    exact_paths_path.write_text(
        "\n".join(exact_paths) + ("\n" if exact_paths else ""), encoding="utf-8"
    )
    intervals_path = args.output_dir / "refill_tracker_intervals.csv"
    _write_intervals(
        intervals_path,
        chosen,
        args.existing_intervals,
        observation_seconds=args.observation_seconds,
        warmup_seconds=args.warmup_seconds,
    )
    target_mapping_path = None
    if args.candidate_label_mapping is not None:
        target_mapping_path = args.output_dir / "target_candidate_label_mapping.csv"
        _write_target_candidate_mapping(args.candidate_label_mapping, target_mapping_path, step_ids)
    report = {
        "format_version": 1,
        "target_per_class": args.target_per_class,
        "max_classes": args.max_classes,
        "min_current_usable": args.min_current_usable,
        "target_step_ids": sorted(step_ids),
        "dropped_step_ids": dropped_step_ids,
        "observed_pass_rate": observed_pass_rate,
        "expected_refill_pass_rate": expected_pass_rate,
        "selected_annotations_sha256": file_sha256(args.selected_annotations),
        "reserve_annotations_sha256": file_sha256(args.reserve_annotations),
        "qc_audit_sha256": file_sha256(args.qc_audit),
        "classes_with_deficit": sum(value > 0 for value in deficits.values()),
        "refill_annotations": len(chosen),
        "refill_takes": len(take_uids),
        "new_takes": len(take_uids - downloaded_takes),
        "passed_by_step": dict(sorted(passed.items())),
        "deficit_by_step": dict(sorted(deficits.items())),
        "refill_quota_by_step": dict(sorted(refill_quotas.items())),
        "annotations": str(annotations_path),
        "exact_paths": str(exact_paths_path),
        "tracker_intervals": str(intervals_path),
        "target_candidate_label_mapping": (
            str(target_mapping_path) if target_mapping_path is not None else None
        ),
    }
    (args.output_dir / "refill_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plan the smallest reserve refill after formal QC."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--selected-annotations", type=Path, required=True)
    parser.add_argument("--reserve-annotations", type=Path, required=True)
    parser.add_argument("--existing-intervals", type=Path, required=True)
    parser.add_argument("--qc-audit", type=Path, required=True)
    parser.add_argument("--validation-annotations", type=Path)
    parser.add_argument("--candidate-label-mapping", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-per-class", type=int, default=30)
    parser.add_argument("--max-classes", type=int)
    parser.add_argument("--min-current-usable", type=int, default=0)
    parser.add_argument("--expected-pass-rate", type=float)
    parser.add_argument("--observation-seconds", type=float, default=4.0)
    parser.add_argument("--warmup-seconds", type=float, default=1.0)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    for name in (
        "data_root",
        "manifest",
        "selected_annotations",
        "reserve_annotations",
        "existing_intervals",
        "qc_audit",
        "output_dir",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.validation_annotations is not None:
        args.validation_annotations = args.validation_annotations.expanduser().resolve()
    if args.candidate_label_mapping is not None:
        args.candidate_label_mapping = args.candidate_label_mapping.expanduser().resolve()
    print(json.dumps(plan_refill(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
