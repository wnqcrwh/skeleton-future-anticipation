import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from skeleton_future_anticipation.ego_exo4d import file_sha256, load_label_mapping
from skeleton_future_anticipation.parts import COCO17_JOINT_NAMES
from skeleton_future_anticipation.prepare import (
    GroundingDinoDetector,
    _final_mapping_command,
    _formal_spatial_preflight,
    _require_visual_inputs_for_samples,
    _validate_candidate_mapping,
    _validate_final_mapping,
    main,
)

FIXTURES = Path(__file__).parent / "fixtures/ego_exo4d"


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


def _visual_sample(take_uid: str, exo_video: Path) -> SimpleNamespace:
    sample = SimpleNamespace(
        exo_video=exo_video,
        exo_calibration=FIXTURES / "gopro_calibs.csv",
        exo_camera="cam02",
    )
    return SimpleNamespace(
        group=SimpleNamespace(segment=SimpleNamespace(take_uid=take_uid)),
        horizons=(sample,),
    )


def test_visual_inputs_only_require_pose_qualified_takes(tmp_path: Path) -> None:
    qualified_rgb = tmp_path / "qualified.mp4"
    qualified_rgb.touch()

    _require_visual_inputs_for_samples([_visual_sample("qualified", qualified_rgb)])


def test_pose_qualified_take_with_missing_rgb_aborts(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="exo RGB"):
        _require_visual_inputs_for_samples(
            [_visual_sample("qualified", tmp_path / "missing.mp4")]
        )


def test_raw_pose_can_pass_while_formal_model_space_pose_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    horizons = tuple(SimpleNamespace() for _ in range(4))
    sample = SimpleNamespace(horizons=horizons)
    contract = SimpleNamespace(
        observation_frames=60,
        model_fps=15.0,
        source_pose_fps=30.0,
        pose_filter_mode="legacy",
        min_observation_frame_coverage=0.75,
        min_observation_joint_coverage=0.5,
        part_thresholds=None,
    )
    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare.load_observation_pose",
        lambda *_a, **_k: SimpleNamespace(),
    )
    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare.observation_pose_passes",
        lambda *_a, **_k: False,
    )
    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare.read_video_frames",
        lambda *_a, **_k: pytest.fail("RGB ran after formal pose rejection"),
    )

    usable, rejected = _formal_spatial_preflight([sample], contract)

    assert usable == []
    assert rejected == {"not_4_of_4_spatial_pose_usable": 1}


def test_pose_class_pruning_happens_before_visual_requirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contract = SimpleNamespace(
        observation_frames=60,
        model_fps=15.0,
        source_pose_fps=30.0,
        pose_filter_mode="legacy",
        min_observation_frame_coverage=0.75,
        min_observation_joint_coverage=0.5,
        part_thresholds=None,
        min_usable_annotation_count=10,
    )
    pose_qualified = [
        SimpleNamespace(group=SimpleNamespace(segment=SimpleNamespace(step_unique_id=10)))
        for _ in range(9)
    ]
    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare._validate_candidate_mapping", lambda *_a, **_k: None
    )
    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare.load_label_mapping", lambda *_a, **_k: {10: 0}
    )
    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare._preflight_contract", lambda *_a, **_k: contract
    )
    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare.load_take_streams", lambda *_a, **_k: {}
    )
    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare.load_keystep_segments", lambda *_a, **_k: []
    )
    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare.build_anticipation_windows", lambda *_a, **_k: []
    )
    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare.build_annotation_groups", lambda *_a, **_k: []
    )
    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare.build_annotation_sample_manifest",
        lambda *_a, **_k: [],
    )
    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare._pose_preflight",
        lambda *_a, **_k: (pose_qualified, [], {}),
    )
    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare._require_visual_inputs_for_samples",
        lambda *_a, **_k: pytest.fail("visual requirements ran before pose class pruning"),
    )
    args = SimpleNamespace(
        candidate_label_mapping=tmp_path / "mapping.csv",
        train_annotations=tmp_path / "train.json",
        takes=tmp_path / "takes.json",
        data_root=tmp_path,
        train_body_pose_dir=tmp_path,
        train_camera_pose_dir=tmp_path,
    )

    with pytest.raises(ValueError, match="pose-qualified"):
        _final_mapping_command(args)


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
