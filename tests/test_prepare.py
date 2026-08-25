import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from skeleton_future_anticipation.ego_exo4d import (
    TakeStreams,
    file_sha256,
    load_label_mapping,
)
from skeleton_future_anticipation.parts import COCO17_JOINT_NAMES
from skeleton_future_anticipation.prepare import (
    GroundingDinoDetector,
    _require_core_inputs,
    _validate_candidate_mapping,
    _validate_final_mapping,
    main,
)


class FakeInputs(dict):
    input_ids = torch.ones(2, 1, dtype=torch.long)

    def to(self, _device: torch.device) -> "FakeInputs":
        return self


class FakeProcessor:
    def __init__(self) -> None:
        self.arguments = None

    def __call__(self, **kwargs) -> FakeInputs:
        self.arguments = kwargs
        return FakeInputs(pixel_values=torch.ones(2, 3, 4, 5))

    def post_process_grounded_object_detection(self, *_args, **_kwargs):
        return [
            {"boxes": torch.tensor([[0.0, 0.0, 2.0, 2.0]]), "scores": torch.tensor([0.8])},
            {"boxes": torch.empty(0, 4), "scores": torch.empty(0)},
        ]


class FakeModel:
    def __call__(self, **_kwargs) -> SimpleNamespace:
        return SimpleNamespace()


def test_grounding_dino_does_not_rescale_unit_range_frames_twice() -> None:
    detector = GroundingDinoDetector.__new__(GroundingDinoDetector)
    detector.processor = FakeProcessor()
    detector.model = FakeModel()
    detector.device = torch.device("cpu")
    detector.box_threshold = 0.15
    detector.text_threshold = 0.2

    detections = detector(torch.ones(2, 3, 4, 5), ("cup",))

    assert detector.processor.arguments["do_rescale"] is False
    assert [result.shape for result in detections] == [(1, 5), (0, 5)]


def test_label_mapping_uses_every_observed_training_class(tmp_path: Path, capsys) -> None:
    annotations = (
        Path(__file__).parents[1]
        / "experiments/ego_exo4d_probe/sample/keystep_segment_train.json"
    )
    output = tmp_path / "mapping.csv"
    main(
        [
            "label-mapping",
            "--train-annotations",
            str(annotations),
            "--output",
            str(output),
            "--min-count",
            "1",
        ]
    )
    assert load_label_mapping(output) == {824: 0, 843: 1, 1567: 2}
    metadata = json.loads(output.with_suffix(".csv.metadata.json").read_text())
    assert metadata["source"] == "observed_training_labels"
    assert metadata["num_classes"] == 3
    assert '"num_classes": 3' in capsys.readouterr().out


def test_mapping_stage_and_hash_guards_reject_wrong_artifacts(tmp_path: Path) -> None:
    mapping = tmp_path / "mapping.csv"
    mapping.write_text("label_id,step_unique_id\n0,10\n", encoding="utf-8")
    metadata_path = mapping.with_suffix(".csv.metadata.json")
    metadata_path.write_text(
        json.dumps(
            {
                "stage": "raw_candidate_pruning",
                "source_split": "train",
                "mapping_sha256": file_sha256(mapping),
            }
        ),
        encoding="utf-8",
    )
    _validate_candidate_mapping(mapping)
    with pytest.raises(ValueError, match="final_usable_vocabulary"):
        _validate_final_mapping(mapping)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["mapping_sha256"] = "wrong"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="raw_candidate_pruning"):
        _validate_candidate_mapping(mapping)


def test_final_artifact_preparation_aborts_on_incomplete_core_inputs(tmp_path: Path) -> None:
    group = SimpleNamespace(segment=SimpleNamespace(take_uid="take"))
    streams = {
        "take": TakeStreams(
            take_uid="take",
            take_name="take",
            best_exo_camera="cam02",
            ego_camera="aria01",
            exo_video=Path("takes/take/cam02.mp4"),
            ego_video=Path("takes/take/aria01.mp4"),
        )
    }
    body_dir = tmp_path / "body"
    camera_dir = tmp_path / "camera"
    body_dir.mkdir()
    camera_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="exo RGB"):
        _require_core_inputs(
            [group],
            streams,
            data_root=tmp_path,
            body_pose_dir=body_dir,
            camera_pose_dir=camera_dir,
        )


def test_select_takes_writes_only_pose_covered_uids(tmp_path: Path) -> None:
    data_root = tmp_path / "ego_exo4d"
    annotations = data_root / "annotations"
    body_dir = annotations / "ego_pose/train/body/annotation"
    camera_dir = annotations / "ego_pose/train/camera_pose"
    body_dir.mkdir(parents=True)
    camera_dir.mkdir(parents=True)
    takes = []
    segments = []
    for take_uid in ("covered", "nose-only"):
        takes.append(
            {
                "take_uid": take_uid,
                "take_name": take_uid,
                "root_dir": f"takes/{take_uid}",
                "is_dropped": False,
                "best_exo": "cam02",
                "frame_aligned_videos": {
                    "aria01": {
                        "rgb": {"relative_path": "frame_aligned_videos/aria01.mp4"}
                    },
                    "cam02": {
                        "0": {"relative_path": "frame_aligned_videos/cam02.mp4"}
                    },
                },
            }
        )
        segments.append(
            {
                "take_uid": take_uid,
                "take_name": take_uid,
                "scenario_name": "test",
                "start_time": 5.0,
                "end_time": 6.0,
                "step_unique_id": 10,
                "step_name": "stir mixture",
            }
        )
        names = COCO17_JOINT_NAMES if take_uid == "covered" else ("nose",)
        entry = {
            "annotation2D": {
                "cam02": {name: {"x": 8.0, "y": 8.0} for name in names}
            }
        }
        (body_dir / f"{take_uid}.json").write_text(
            json.dumps({str(frame): [entry] for frame in range(8, 68)}),
            encoding="utf-8",
        )
        (camera_dir / f"{take_uid}.json").write_text(
            json.dumps(
                {
                    "cam02": {
                        "camera_intrinsics": [
                            [1.0, 0.0, 8.0],
                            [0.0, 1.0, 8.0],
                            [0.0, 0.0, 1.0],
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )
    (data_root / "takes.json").write_text(json.dumps(takes), encoding="utf-8")
    (annotations / "keystep_train.json").write_text(
        json.dumps({"segments": segments}), encoding="utf-8"
    )
    mapping = tmp_path / "mapping.csv"
    mapping.write_text(
        "label_id,step_unique_id,step_name\n0,10,stir mixture\n", encoding="utf-8"
    )
    mapping.with_suffix(".csv.metadata.json").write_text(
        json.dumps(
            {
                "stage": "raw_candidate_pruning",
                "source_split": "train",
                "mapping_sha256": file_sha256(mapping),
                "train_annotations_sha256": file_sha256(
                    annotations / "keystep_train.json"
                ),
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "artifacts"

    main(
        [
            "select-takes",
            "--data-root",
            str(data_root),
            "--label-mapping",
            str(mapping),
            "--output-dir",
            str(output),
            "--splits",
            "train",
            "--horizons",
            "0.5",
            "--source-pose-fps",
            "15",
        ]
    )

    assert (output / "train_take_uids.txt").read_text(encoding="utf-8") == "covered\n"
    report = json.loads((output / "take_selection.json").read_text(encoding="utf-8"))
    assert report["splits"]["train"]["takes_with_pose_files"] == 2
    assert report["splits"]["train"]["selected_takes"] == 1
