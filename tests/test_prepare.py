from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from skeleton_future_anticipation.ego_exo4d import (
    REQUIRED_HORIZONS,
    AnticipationAnnotationGroup,
    AnticipationWindow,
    CorePreflightContract,
    EgoExo4DAnnotationSample,
    EgoExo4DSample,
    KeystepSegment,
    SampledPose,
    file_sha256,
    load_label_mapping,
    load_usable_annotation_manifest,
)
from skeleton_future_anticipation.external_pose import EXTERNAL_POSE_FORMAT_VERSION
from skeleton_future_anticipation.prepare import (
    GroundingDinoDetector,
    _formal_spatial_preflight,
    _iter_preflight_samples,
    _select_balanced_class_samples,
    _validate_candidate_mapping,
    _validate_final_mapping,
    _write_usable_manifest,
    main,
    parse_args,
)


class FakeInputs(dict):
    input_ids = torch.ones(2, 1, dtype=torch.long)

    def to(self, _device: torch.device) -> FakeInputs:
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


def contract() -> CorePreflightContract:
    return CorePreflightContract(
        required_horizons=(0.5, 1.0, 2.0, 4.0),
        observation_frames=60,
        model_fps=15,
        source_pose_fps=15,
        min_observation_frame_coverage=0.75,
        min_observation_joint_coverage=0.5,
        min_root_coverage=0.5,
        min_median_confidence=0.3,
        min_active_hand_coverage=0.1,
        max_missing_frame_gap=6,
        min_usable_annotation_count=30,
    )


def test_preflight_progress_is_reported_every_100_items(capsys) -> None:
    samples = list(range(205))

    assert list(_iter_preflight_samples(samples)) == samples

    progress = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [item["processed"] for item in progress] == [100, 200, 205]
    assert all(item["total"] == 205 for item in progress)


def test_class_cap_is_deterministic_and_round_robins_takes() -> None:
    samples = []
    for take_index in range(3):
        for annotation_index in range(3):
            segment = KeystepSegment(
                f"take-{take_index}",
                f"take-{take_index}",
                "scenario",
                10.0 + annotation_index,
                11.0 + annotation_index,
                10,
                0,
                "step",
            )
            windows = tuple(
                AnticipationWindow(segment, horizon, 0, 4) for horizon in REQUIRED_HORIZONS
            )
            samples.append(
                EgoExo4DAnnotationSample(
                    AnticipationAnnotationGroup(segment, windows),
                    tuple(
                        EgoExo4DSample(window, 0, Path("video.mp4"), "cam01") for window in windows
                    ),
                )
            )

    selected = _select_balanced_class_samples(samples, max_per_class=5, seed=7)
    repeated = _select_balanced_class_samples(samples, max_per_class=5, seed=7)

    assert len(selected) == 5
    assert len({item.group.segment.take_uid for item in selected}) == 3
    assert [item.group.segment.start_time for item in selected] == [
        item.group.segment.start_time for item in repeated
    ]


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


def test_label_mapping_uses_every_observed_training_class(tmp_path: Path) -> None:
    annotations = (
        Path(__file__).parents[1] / "experiments/ego_exo4d_probe/sample/keystep_segment_train.json"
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


def test_mapping_stage_and_hash_guards_reject_wrong_artifacts(tmp_path: Path) -> None:
    mapping = tmp_path / "mapping.csv"
    mapping.write_text("label_id,step_unique_id\n0,10\n", encoding="utf-8")
    metadata = {
        "stage": "raw_candidate_pruning",
        "source_split": "train",
        "mapping_sha256": file_sha256(mapping),
    }
    metadata_path = mapping.with_suffix(".csv.metadata.json")
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    _validate_candidate_mapping(mapping)
    with pytest.raises(ValueError, match="final_usable_vocabulary"):
        _validate_final_mapping(mapping)


def test_prepare_parser_exposes_only_external_pose_finalization() -> None:
    final = parse_args(
        [
            "final-mapping",
            "--data-root",
            "/data",
            "--takes",
            "/data/takes.json",
            "--candidate-label-mapping",
            "/data/mapping.csv",
            "--train-annotations",
            "/data/train.json",
            "--tracked-pose-dir",
            "/data/tracks",
            "--output",
            "/data/final.csv",
        ]
    )
    assert final.source_pose_fps == 15
    assert final.min_observation_frame_coverage == 0.9
    assert final.max_annotations_per_class is None
    assert final.selection_seed == 20261129
    assert not hasattr(final, "train_body_pose_dir")
    assert not hasattr(final, "teacher_fps")


def test_formal_preflight_requires_passed_cuda_rtmw_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "take.mp4"
    video.write_bytes(b"video")
    segment = KeystepSegment("take", "take", "assembly", 10, 12, 10, 0, "step")
    windows = tuple(AnticipationWindow(segment, horizon, 5, 9) for horizon in REQUIRED_HORIZONS)
    group = AnticipationAnnotationGroup(segment, windows)
    item = EgoExo4DAnnotationSample(
        group,
        tuple(EgoExo4DSample(window, 0, video, "cam01") for window in windows),
    )
    tracks = tmp_path / "tracks"
    tracks.mkdir()
    track = tracks / "take.npz"
    np.savez(track, image_size=np.asarray((2, 2)), source_fps=np.asarray(15.0))
    sidecar = track.with_suffix(".npz.json")
    provenance = {
        "take_uid": "take",
        "track_key": "rtmw:take",
        "format_version": EXTERNAL_POSE_FORMAT_VERSION,
        "artifact_sha256": file_sha256(track),
        "video_sha256": file_sha256(video),
        "execution_provider": "CUDAExecutionProvider",
        "model": {
            "keypoints": 133,
            "detector_sha256": "a" * 64,
            "pose_sha256": "b" * 64,
        },
        "passed": True,
    }
    sidecar.write_text(json.dumps(provenance), encoding="utf-8")

    class FakeTransform:
        def valid_pixel_mask(self, image_size: tuple[int, int]) -> torch.Tensor:
            return torch.ones(image_size, dtype=torch.bool)

    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare.build_observation_timestamps",
        lambda *_args, **_kwargs: [0.0],
    )
    decode_calls = []

    def fake_video_reader(*_args, **_kwargs):
        decode_calls.append(True)
        return (2, 2), torch.ones(1, dtype=torch.bool)

    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare.probe_video_frames", fake_video_reader
    )
    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare.build_exo_spatial_transform",
        lambda *_args, **_kwargs: FakeTransform(),
    )
    pose = SampledPose(torch.ones(1, 133, 3), torch.ones(1, 133, dtype=torch.bool), (0,))
    pose_calls = []

    def fake_pose_reader(*_args, **kwargs):
        pose_calls.append(True)
        assert kwargs["image_size"] == (2, 2)
        return pose

    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare.load_wholebody_track", fake_pose_reader
    )

    usable, rejected, audit = _formal_spatial_preflight([item], contract(), tracks)
    assert len(usable) == 1
    assert not rejected
    assert audit[0]["usable"] is True
    assert len(decode_calls) == len(pose_calls) == 1

    sidecar.write_text(json.dumps({**provenance, "passed": False}), encoding="utf-8")
    usable, rejected, audit = _formal_spatial_preflight([item], contract(), tracks)
    assert not usable
    assert rejected == {"invalid_wholebody133_provenance": 1}
    assert audit[0]["usable"] is False

    np.savez(track, image_size=np.asarray((100, 200)), source_fps=np.asarray(15.0))
    mismatched_size_provenance = {
        **provenance,
        "artifact_sha256": file_sha256(track),
    }
    sidecar.write_text(json.dumps(mismatched_size_provenance), encoding="utf-8")
    usable, rejected, audit = _formal_spatial_preflight([item], contract(), tracks)
    assert not usable
    assert rejected == {"not_4_of_4_wholebody133_rgb_usable": 1}
    assert audit[0]["usable"] is False


def test_usable_manifest_writer_never_emits_null_pose_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    track = tmp_path / "tracks" / "take.npz"
    track.parent.mkdir()
    track.write_bytes(b"pose")
    sample = SimpleNamespace(
        tracked_pose=track,
        pose_track_key="rtmw:take",
        tracked_pose_sha256=file_sha256(track),
    )
    segment = SimpleNamespace(take_uid="take", step_unique_id=10, target_id=0)
    item = SimpleNamespace(group=SimpleNamespace(segment=segment), horizons=(sample,))
    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare.annotation_key", lambda _segment: "take|10"
    )
    monkeypatch.setattr(
        "skeleton_future_anticipation.prepare.calibration_manifest_sha256",
        lambda _samples: "d" * 64,
    )
    mapping = tmp_path / "mapping.csv"
    annotations = tmp_path / "train.json"
    takes = tmp_path / "takes.json"
    mapping.write_text("mapping", encoding="utf-8")
    annotations.write_text("annotations", encoding="utf-8")
    takes.write_text("takes", encoding="utf-8")
    output = tmp_path / "usable.json"

    _write_usable_manifest(
        output,
        split="train",
        mapping_path=mapping,
        annotations_path=annotations,
        takes_path=takes,
        contract=contract(),
        samples=[item],
    )

    _, entries = load_usable_annotation_manifest(output)
    assert entries[0].tracked_pose_path == "take.npz"
    assert entries[0].pose_track_key == "rtmw:take"
