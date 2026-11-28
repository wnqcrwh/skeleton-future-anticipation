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


def _usable_keys(path: Path) -> set[str]:
    rows = _read_csv(path, {"annotation_key", "usable"})
    return {
        row["annotation_key"]
        for row in rows
        if row["usable"].strip().lower() in {"1", "true", "yes"}
    }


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
    if min(args.observation_seconds, args.warmup_seconds) < 0:
        raise ValueError("observation and warmup seconds must be non-negative")
    selected = _read_csv(args.selected_annotations, set(ANNOTATION_FIELDS))
    reserve = _read_csv(args.reserve_annotations, set(ANNOTATION_FIELDS))
    usable = _usable_keys(args.qc_audit)
    step_ids = {int(row["step_unique_id"]) for row in selected}
    passed = Counter(
        int(row["step_unique_id"]) for row in selected if row["annotation_key"] in usable
    )
    deficits = {step_id: max(0, args.target_per_class - passed[step_id]) for step_id in step_ids}
    downloaded_takes = {row["take_uid"] for row in selected}
    candidates: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in reserve:
        step_id = int(row["step_unique_id"])
        if step_id in deficits:
            candidates[step_id].append(row)
    chosen: list[dict[str, str]] = []
    shortages: dict[int, int] = {}
    for step_id in sorted(deficits):
        needed = deficits[step_id]
        ordered = sorted(
            candidates[step_id],
            key=lambda row: (
                row["take_uid"] not in downloaded_takes,
                row["take_uid"],
                row["annotation_key"],
            ),
        )
        chosen.extend(ordered[:needed])
        if len(ordered) < needed:
            shortages[step_id] = needed - len(ordered)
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
    report = {
        "format_version": 1,
        "target_per_class": args.target_per_class,
        "selected_annotations_sha256": file_sha256(args.selected_annotations),
        "reserve_annotations_sha256": file_sha256(args.reserve_annotations),
        "qc_audit_sha256": file_sha256(args.qc_audit),
        "classes_with_deficit": sum(value > 0 for value in deficits.values()),
        "refill_annotations": len(chosen),
        "refill_takes": len(take_uids),
        "new_takes": len(take_uids - downloaded_takes),
        "passed_by_step": dict(sorted(passed.items())),
        "deficit_by_step": dict(sorted(deficits.items())),
        "annotations": str(annotations_path),
        "exact_paths": str(exact_paths_path),
        "tracker_intervals": str(intervals_path),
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
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-per-class", type=int, default=30)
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
    print(json.dumps(plan_refill(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
