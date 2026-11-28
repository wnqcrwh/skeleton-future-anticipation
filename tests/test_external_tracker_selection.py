from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import pytest

from experiments.ego_exo4d_probe.select_external_tracker_takes import (
    SelectionInputs,
    load_manifest_rows,
    select_external_tracker_takes,
)

MANIFEST_COLUMNS = (
    "file_id",
    "bucket",
    "key",
    "path",
    "size",
    "md5",
    "part",
    "is_metadata",
    "uid",
    "unit_name",
    "university",
    "view",
    "benchmarks",
    "splits",
    "file_type",
    "meta_status",
    "meta",
)


def _take(uid: str) -> dict[str, object]:
    return {
        "take_uid": uid,
        "take_name": uid,
        "root_dir": f"takes/{uid}",
        "duration_sec": 30.0,
        "is_dropped": False,
        "best_exo": "cam01",
        "frame_aligned_videos": {
            "cam01": {
                "0": {"relative_path": "frame_aligned_videos/cam01.mp4"},
            },
            "aria01": {
                "rgb": {"relative_path": "frame_aligned_videos/aria01_214-1.mp4"},
            },
        },
    }


def _annotation_take(uid: str, steps: tuple[int, ...]) -> dict[str, object]:
    return {
        "take_uid": uid,
        "take_name": uid,
        "scenario": "test scenario",
        "segments": [
            {
                "start_time": 10.0 + 10.0 * index,
                "end_time": 12.0 + 10.0 * index,
                "step_unique_id": step,
                "step_name": f"step {step}",
            }
            for index, step in enumerate(steps)
        ],
    }


def _write_manifest(path: Path, uids: tuple[str, ...]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        stream.write("# vizo-manifest format=3 dataset=egoexo4d release=v2 files=6 bytes=600\n")
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for uid in uids:
            for relative_path, part, view, file_type in (
                (
                    f"takes/{uid}/frame_aligned_videos/downscaled/448/cam01.mp4",
                    "downscaled_takes/448",
                    "exo",
                    "video",
                ),
                (
                    f"takes/{uid}/trajectory/gopro_calibs.csv",
                    "take_trajectory",
                    "",
                    "csv",
                ),
            ):
                writer.writerow(
                    {
                        "file_id": uid,
                        "bucket": "bucket",
                        "key": relative_path,
                        "path": relative_path,
                        "size": 100,
                        "md5": "",
                        "part": part,
                        "is_metadata": "false",
                        "uid": uid,
                        "unit_name": uid,
                        "university": "test",
                        "view": view,
                        "benchmarks": "keystep",
                        "splits": "train;val",
                        "file_type": file_type,
                        "meta_status": "ok",
                        "meta": "",
                    }
                )


def test_manifest_reader_rejects_unrelated_parts(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv.gz"
    _write_manifest(manifest, ("take-1",))

    release, rows = load_manifest_rows(manifest)

    assert release == "v2"
    assert {row.part for row in rows} == {"downscaled_takes/448", "take_trajectory"}


def test_external_tracker_selection_is_train_owned(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    annotations = data_root / "annotations"
    annotations.mkdir(parents=True)
    (data_root / "takes.json").write_text(
        json.dumps([_take("train-a"), _take("train-b"), _take("val-a")]),
        encoding="utf-8",
    )
    (annotations / "keystep_train.json").write_text(
        json.dumps(
            {
                "annotations": {
                    "train-a": _annotation_take("train-a", (10, 10)),
                    "train-b": _annotation_take("train-b", (20,)),
                }
            }
        ),
        encoding="utf-8",
    )
    (annotations / "keystep_val.json").write_text(
        json.dumps({"annotations": {"val-a": _annotation_take("val-a", (10, 20))}}),
        encoding="utf-8",
    )
    mapping = tmp_path / "mapping.csv"
    mapping.write_text(
        "label_id,step_unique_id\n0,10\n1,20\n",
        encoding="utf-8",
    )
    manifest = data_root / "manifest.csv.gz"
    _write_manifest(manifest, ("train-a", "train-b", "val-a"))
    output_dir = tmp_path / "output"

    report = select_external_tracker_takes(
        SelectionInputs(
            data_root=data_root,
            manifest=manifest,
            label_mapping=mapping,
            train_annotations=annotations / "keystep_train.json",
            val_annotations=annotations / "keystep_val.json",
            output_dir=output_dir,
            min_train_annotations=2,
        )
    )

    assert report["retained_train_classes"] == 1
    assert report["validation_classes_present"] == 1
    assert report["train"]["selected_annotations"] == 2
    assert report["val"]["selected_annotations"] == 1
    assert (output_dir / "external_tracker_train_take_uids.txt").read_text() == "train-a\n"
    assert (output_dir / "external_tracker_val_take_uids.txt").read_text() == "val-a\n"
    assert (output_dir / "external_tracker_exact_paths.txt").read_text().splitlines() == [
        "takes/train-a/frame_aligned_videos/downscaled/448/cam01.mp4",
        "takes/train-a/trajectory/gopro_calibs.csv",
        "takes/val-a/frame_aligned_videos/downscaled/448/cam01.mp4",
        "takes/val-a/trajectory/gopro_calibs.csv",
    ]
    with (output_dir / "external_tracker_intervals.csv").open(newline="") as stream:
        intervals = list(csv.DictReader(stream))
    assert [(row["split"], row["take_uid"]) for row in intervals] == [
        ("train", "train-a"),
        ("train", "train-a"),
        ("val", "val-a"),
    ]
    assert [(row["start_time"], row["end_time"]) for row in intervals[:2]] == [
        ("1.000000", "9.500000"),
        ("11.000000", "19.500000"),
    ]
    assert report["train"]["tracker_hours_with_warmup"] == 17 / 3600


def test_external_tracker_selection_balances_classes_before_download(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "data"
    annotations = data_root / "annotations"
    annotations.mkdir(parents=True)
    (data_root / "takes.json").write_text(
        json.dumps([_take("train-a"), _take("train-b"), _take("val-a")]),
        encoding="utf-8",
    )
    (annotations / "keystep_train.json").write_text(
        json.dumps(
            {
                "annotations": {
                    "train-a": _annotation_take("train-a", (10, 10)),
                    "train-b": _annotation_take("train-b", (20, 20)),
                }
            }
        ),
        encoding="utf-8",
    )
    (annotations / "keystep_val.json").write_text(
        json.dumps({"annotations": {"val-a": _annotation_take("val-a", (10, 20))}}),
        encoding="utf-8",
    )
    mapping = tmp_path / "mapping.csv"
    mapping.write_text(
        "candidate_label_id,label_id,step_unique_id,step_name,scenario_name,raw_count\n"
        "0,0,10,step 10,test scenario,2\n"
        "1,1,20,step 20,test scenario,2\n",
        encoding="utf-8",
    )
    manifest = data_root / "manifest.csv.gz"
    _write_manifest(manifest, ("train-a", "train-b", "val-a"))
    output_dir = tmp_path / "output"

    report = select_external_tracker_takes(
        SelectionInputs(
            data_root=data_root,
            manifest=manifest,
            label_mapping=mapping,
            train_annotations=annotations / "keystep_train.json",
            val_annotations=annotations / "keystep_val.json",
            output_dir=output_dir,
            min_train_annotations=2,
            max_classes=1,
            train_annotations_per_class=1,
            val_annotations_per_class=1,
        )
    )

    assert report["retained_train_classes"] == 1
    assert report["train"]["selected_annotations"] == 1
    assert report["val"]["selected_annotations"] == 1
    with (output_dir / "external_tracker_label_mapping.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["label_id"], row["step_unique_id"]) for row in rows] == [("0", "10")]
    with (output_dir / "external_tracker_train_annotations.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        selected = list(csv.DictReader(stream))
    assert len(selected) == 1
    assert selected[0]["step_unique_id"] == "10"
    with (output_dir / "external_tracker_train_reserve.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        reserve = list(csv.DictReader(stream))
    assert len(reserve) == 1
    assert reserve[0]["step_unique_id"] == "10"


def test_external_tracker_selection_rejects_take_leakage(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    annotations = data_root / "annotations"
    annotations.mkdir(parents=True)
    (data_root / "takes.json").write_text(
        json.dumps([_take("shared")]),
        encoding="utf-8",
    )
    payload = json.dumps({"annotations": {"shared": _annotation_take("shared", (10,))}})
    (annotations / "keystep_train.json").write_text(payload, encoding="utf-8")
    (annotations / "keystep_val.json").write_text(payload, encoding="utf-8")
    mapping = tmp_path / "mapping.csv"
    mapping.write_text("label_id,step_unique_id\n0,10\n", encoding="utf-8")
    manifest = data_root / "manifest.csv.gz"
    _write_manifest(manifest, ("shared",))

    with pytest.raises(ValueError, match="train and validation take sets overlap"):
        select_external_tracker_takes(
            SelectionInputs(
                data_root=data_root,
                manifest=manifest,
                label_mapping=mapping,
                train_annotations=annotations / "keystep_train.json",
                val_annotations=annotations / "keystep_val.json",
                output_dir=tmp_path / "output",
                min_train_annotations=1,
            )
        )
