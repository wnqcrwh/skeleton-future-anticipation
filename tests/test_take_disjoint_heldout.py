from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

from experiments.ego_exo4d_probe.select_take_disjoint_heldout import (
    HeldoutInputs,
    select_take_disjoint_heldout,
)
from tests.test_external_tracker_selection import (
    MANIFEST_COLUMNS,
    _annotation_take,
    _take,
)


def _write_manifest(path: Path, uids: tuple[str, ...]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        stream.write("# vizo-manifest format=3 dataset=egoexo4d release=v2 files=12 bytes=1200\n")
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


def test_heldout_selection_excludes_current_takes_and_fills_from_train(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "data"
    annotations = data_root / "annotations"
    annotations.mkdir(parents=True)
    uids = ("model-train", "fresh-train", "model-val", "fresh-val")
    (data_root / "takes.json").write_text(
        json.dumps([_take(uid) for uid in uids]), encoding="utf-8"
    )
    train_annotations = annotations / "keystep_train.json"
    val_annotations = annotations / "keystep_val.json"
    train_annotations.write_text(
        json.dumps(
            {
                "annotations": {
                    "model-train": _annotation_take("model-train", (10,)),
                    "fresh-train": _annotation_take("fresh-train", (20,)),
                }
            }
        ),
        encoding="utf-8",
    )
    val_annotations.write_text(
        json.dumps(
            {
                "annotations": {
                    "model-val": _annotation_take("model-val", (20,)),
                    "fresh-val": _annotation_take("fresh-val", (10,)),
                }
            }
        ),
        encoding="utf-8",
    )
    mapping = tmp_path / "mapping.csv"
    mapping.write_text("label_id,step_unique_id\n0,10\n1,20\n", encoding="utf-8")
    train_manifest = tmp_path / "train_usable.json"
    val_manifest = tmp_path / "val_usable.json"
    train_manifest.write_text(
        json.dumps({"entries": [{"take_uid": "model-train"}]}), encoding="utf-8"
    )
    val_manifest.write_text(json.dumps({"entries": [{"take_uid": "model-val"}]}), encoding="utf-8")
    manifest = data_root / "manifest.csv.gz"
    _write_manifest(manifest, uids)
    output_dir = tmp_path / "heldout"

    report = select_take_disjoint_heldout(
        HeldoutInputs(
            data_root=data_root,
            manifest=manifest,
            label_mapping=mapping,
            train_annotations=train_annotations,
            val_annotations=val_annotations,
            train_usable_manifest=train_manifest,
            val_usable_manifest=val_manifest,
            output_dir=output_dir,
            annotations_per_class=1,
            min_annotations_per_class=1,
        )
    )

    assert report["overlap"] == {
        "with_current_train_takes": 0,
        "with_current_val_takes": 0,
    }
    assert report["selected"]["classes"] == 2
    assert report["selected"]["official_val_takes"] == 1
    assert report["selected"]["official_train_takes"] == 1
    assert (output_dir / "heldout_take_uids.txt").read_text().splitlines() == [
        "fresh-train",
        "fresh-val",
    ]
    with (output_dir / "heldout_annotations.csv").open(newline="") as stream:
        selected = list(csv.DictReader(stream))
    assert sorted((row["label_id"], row["source_split"]) for row in selected) == [
        ("0", "val"),
        ("1", "train"),
    ]
    heldout_payload = json.loads(
        (output_dir / "heldout_annotations.json").read_text(encoding="utf-8")
    )
    assert {row["take_uid"] for row in heldout_payload["segments"]} == {
        "fresh-train",
        "fresh-val",
    }
    assert len((output_dir / "heldout_exact_paths.txt").read_text().splitlines()) == 4
