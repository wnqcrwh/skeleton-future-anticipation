from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/ego_exo4d_probe/plan_tracker_refill.py"
SPEC = importlib.util.spec_from_file_location("plan_tracker_refill", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
refill = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(refill)


def _annotation(key: str, take_uid: str, start: int) -> str:
    return f"{key},{take_uid},0,10,step,scenario,{start},{start + 1}\n"


def _take(uid: str) -> dict[str, object]:
    return {
        "take_uid": uid,
        "take_name": uid,
        "root_dir": f"takes/{uid}",
        "is_dropped": False,
        "best_exo": "cam02",
        "capture": {"root_dir": f"captures/{uid}"},
        "frame_aligned_videos": {
            "cam02": {"0": {"relative_path": "frame_aligned_videos/cam02.mp4"}},
            "aria01": {"rgb": {"relative_path": "frame_aligned_videos/aria01.mp4"}},
        },
    }


def test_refill_prefers_already_downloaded_take_and_preserves_old_intervals(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "data"
    data_root.mkdir()
    (data_root / "takes.json").write_text(
        json.dumps([_take("take-a"), _take("take-b")]), encoding="utf-8"
    )
    header = ",".join(refill.ANNOTATION_FIELDS) + "\n"
    selected = tmp_path / "selected.csv"
    selected.write_text(
        header + _annotation("a1", "take-a", 12) + _annotation("a2", "take-a", 20),
        encoding="utf-8",
    )
    reserve = tmp_path / "reserve.csv"
    reserve.write_text(
        header + _annotation("a3", "take-a", 30) + _annotation("b1", "take-b", 40),
        encoding="utf-8",
    )
    qc = tmp_path / "qc.csv"
    qc.write_text(
        "annotation_key,step_unique_id,usable,reason\n"
        "a1,10,True,passed\n"
        "a2,10,False,not_4_of_4_wholebody133_rgb_usable\n",
        encoding="utf-8",
    )
    intervals = tmp_path / "intervals.csv"
    intervals.write_text(
        "split,interval_id,take_uid,start_time,end_time,annotation_count\n"
        "train,old,take-a,3,19.5,2\n",
        encoding="utf-8",
    )
    manifest = data_root / "manifest.csv"
    paths = []
    for uid in ("take-a", "take-b"):
        paths.extend(
            (
                f"takes/{uid}/frame_aligned_videos/downscaled/448/cam02.mp4",
                f"takes/{uid}/trajectory/gopro_calibs.csv",
            )
        )
    manifest.write_text(
        "# vizo-manifest format=1 dataset=egoexo4d release=v2\npath\n" + "\n".join(paths) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "out"
    args = refill.parse_args(
        [
            "--data-root",
            str(data_root),
            "--manifest",
            str(manifest),
            "--selected-annotations",
            str(selected),
            "--reserve-annotations",
            str(reserve),
            "--existing-intervals",
            str(intervals),
            "--qc-audit",
            str(qc),
            "--output-dir",
            str(output),
            "--target-per-class",
            "2",
            "--expected-pass-rate",
            "1",
        ]
    )

    report = refill.plan_refill(args)

    assert report["refill_annotations"] == 1
    assert report["observed_pass_rate"] == 0.5
    assert report["new_takes"] == 0
    assert "a3,take-a" in (output / "refill_annotations.csv").read_text()
    interval_text = (output / "refill_tracker_intervals.csv").read_text()
    assert "take-a,3.000000,19.500000" in interval_text
    assert "take-a,21.000000,29.500000" in interval_text
    assert "take-b" not in interval_text


def test_refill_spreads_a_capped_class_across_the_take_timeline() -> None:
    rows = [
        {
            "annotation_key": f"a{index}",
            "take_uid": "take-a",
            "start_time": str(index),
        }
        for index in range(10)
    ]

    chosen, remaining = refill._choose_refill_annotations(
        {10: rows},
        {10: 3},
        {"take-a"},
    )

    assert [row["start_time"] for row in chosen] == ["0", "4", "9"]
    assert remaining == {10: 0}


def test_refill_drops_unrecoverable_class_without_blocking_others() -> None:
    selected, dropped = refill._rank_recoverable_step_ids(
        {10, 20, 30},
        passed=Counter({10: 32, 20: 20, 30: 34}),
        reserve_counts=Counter({10: 5, 20: 2, 30: 5}),
        validation_counts=Counter({10: 8, 20: 10, 30: 3}),
        target_per_class=35,
        min_current_usable=20,
        expected_pass_rate=0.75,
        max_classes=2,
    )

    assert selected == [30, 10]
    assert dropped == [20]


def test_target_candidate_mapping_is_reindexed_with_valid_provenance(tmp_path: Path) -> None:
    source = tmp_path / "candidate.csv"
    source.write_text(
        "candidate_label_id,label_id,step_unique_id,step_name,scenario_name,raw_count\n"
        "0,0,10,first,scenario,40\n"
        "1,1,20,second,scenario,50\n"
        "2,2,30,third,scenario,60\n",
        encoding="utf-8",
    )
    source.with_suffix(".csv.metadata.json").write_text(
        json.dumps(
            {
                "stage": "raw_candidate_pruning",
                "source_split": "train",
                "train_annotations_sha256": "a" * 64,
                "mapping_sha256": refill.file_sha256(source),
                "num_classes": 3,
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "target.csv"

    refill._write_target_candidate_mapping(source, output, {30, 10})

    rows = refill._read_csv(output, {"label_id", "step_unique_id"})
    assert [(row["label_id"], row["step_unique_id"]) for row in rows] == [
        ("0", "10"),
        ("1", "30"),
    ]
    metadata = json.loads(output.with_suffix(".csv.metadata.json").read_text())
    assert metadata["stage"] == "raw_candidate_pruning"
    assert metadata["source_mapping_sha256"] == refill.file_sha256(source)
    assert metadata["mapping_sha256"] == refill.file_sha256(output)
    assert metadata["num_classes"] == 2
