from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from skeleton_future_anticipation.ego_exo4d import (
    CorePreflightContract,
    EgoExo4DAnticipationDataset,
    KeystepSegment,
    SampledPose,
    TakeStreams,
    build_anticipation_windows,
    build_sample_manifest,
    file_sha256,
    load_usable_annotation_manifest,
)
from skeleton_future_anticipation.external_pose import (
    external_pose_passes,
    external_pose_quality,
    load_wholebody_track,
)
from skeleton_future_anticipation.spatial import DEFAULT_SPATIAL_FRAME_CONTRACT


def _write_track(path: Path, *, scores: float = 0.9) -> None:
    keypoints = np.zeros((4, 133, 2), dtype=np.float32)
    keypoints[:, :17] = np.array([100.0, 50.0], dtype=np.float32)
    keypoints[:, 5] = np.array([80.0, 50.0], dtype=np.float32)
    keypoints[:, 6] = np.array([120.0, 50.0], dtype=np.float32)
    keypoints[:, 11] = np.array([85.0, 70.0], dtype=np.float32)
    keypoints[:, 12] = np.array([115.0, 70.0], dtype=np.float32)
    confidence = np.zeros((4, 133), dtype=np.float32)
    confidence[:, :17] = scores
    np.savez_compressed(
        path,
        format_version=np.array(1, dtype=np.int64),
        frame_ids=np.arange(30, 34, dtype=np.int64),
        source_fps=np.array(30.0, dtype=np.float64),
        image_size=np.array((101, 201), dtype=np.int64),
        keypoints=keypoints,
        scores=confidence,
    )


def test_wholebody_track_maps_only_coco17_and_preserves_confidence(tmp_path: Path) -> None:
    path = tmp_path / "track.npz"
    _write_track(path)

    pose = load_wholebody_track(
        path,
        (1.0, 31 / 30),
        source_fps=30,
        image_size=(101, 201),
    )

    assert pose.values.shape == (2, 17, 3)
    assert pose.valid.all()
    assert torch.allclose(pose.values[:, 0, :2], torch.zeros(2, 2))
    assert torch.allclose(pose.values[:, :, 2], torch.full((2, 17), 0.9))
    assert pose.source_frames == (30, 31)


def test_wholebody_track_rejects_non_finite_artifacts(tmp_path: Path) -> None:
    path = tmp_path / "track.npz"
    _write_track(path)
    with np.load(path, allow_pickle=False) as artifact:
        arrays = {name: artifact[name] for name in artifact.files}
    arrays["keypoints"][0, 0, 0] = np.nan
    np.savez_compressed(path, **arrays)

    with pytest.raises(ValueError, match="finite"):
        load_wholebody_track(path, (1.0,), source_fps=30, image_size=(101, 201))


def test_external_pose_quality_separates_hard_checks_from_jitter() -> None:
    values = torch.zeros(8, 17, 3)
    values[..., 2] = 0.8
    values[:, 5, 0] = -0.2
    values[:, 6, 0] = 0.2
    values[:, 11, 0] = -0.15
    values[:, 12, 0] = 0.15
    pose = SampledPose(
        values=values,
        valid=torch.ones(8, 17, dtype=torch.bool),
        source_frames=tuple(range(8)),
    )

    metrics = external_pose_quality(pose)

    assert metrics["median_confidence"] == pytest.approx(0.8)
    assert metrics["max_missing_frame_gap"] == 0
    assert metrics["normalized_median_jitter"] == 0
    assert external_pose_passes(pose)


def test_v4_manifest_freezes_external_pose_provenance(tmp_path: Path) -> None:
    pose_path = tmp_path / "track.npz"
    _write_track(pose_path)
    contract = CorePreflightContract(
        required_horizons=(0.5, 1.0, 2.0, 4.0),
        observation_frames=60,
        model_fps=15,
        source_pose_fps=30,
        pose_filter_mode="legacy",
        min_observation_frame_coverage=0.75,
        min_observation_joint_coverage=0.5,
        part_thresholds=None,
        min_usable_annotation_count=25,
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "format_version": 4,
                    "stage": "fixed_usable_annotation_manifest",
                    "split": "train",
                    "mapping_sha256": "a" * 64,
                    "annotations_sha256": "b" * 64,
                    "takes_sha256": "c" * 64,
                    "calibration_manifest_sha256": "d" * 64,
                    "preflight_contract": contract.to_dict(),
                    "spatial_frame_contract": DEFAULT_SPATIAL_FRAME_CONTRACT.to_dict(),
                    "num_annotations": 1,
                },
                "entries": [
                    {
                        "annotation_key": "take|1|5.000000|6.000000",
                        "take_uid": "take",
                        "step_unique_id": 1,
                        "label_id": 0,
                        "tracked_pose_path": "track.npz",
                        "pose_track_key": "train:take:0000:7",
                        "tracked_pose_sha256": file_sha256(pose_path),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    _, entries = load_usable_annotation_manifest(manifest)

    assert entries[0].pose_track_key == "train:take:0000:7"
    assert entries[0].tracked_pose_sha256 == file_sha256(pose_path)


def test_dataset_uses_external_past_pose_when_teacher_is_missing(tmp_path: Path) -> None:
    pose_path = tmp_path / "track.npz"
    keypoints = np.full((5, 133, 2), 7.5, dtype=np.float32)
    scores = np.zeros((5, 133), dtype=np.float32)
    scores[:, :17] = 0.9
    np.savez_compressed(
        pose_path,
        format_version=np.array(1, dtype=np.int64),
        frame_ids=np.arange(5, dtype=np.int64),
        source_fps=np.array(1.0, dtype=np.float64),
        image_size=np.array((16, 16), dtype=np.int64),
        keypoints=keypoints,
        scores=scores,
    )
    segment = KeystepSegment(
        take_uid="take",
        take_name="take",
        scenario="test",
        start_time=5,
        end_time=6,
        step_unique_id=1,
        label_id=0,
        step_name="step",
    )
    stream = TakeStreams(
        take_uid="take",
        take_name="take",
        best_exo_camera="cam01",
        ego_camera="aria01",
        exo_video=Path("exo.mp4"),
        ego_video=Path("ego.mp4"),
    )
    sample = build_sample_manifest(
        build_anticipation_windows([segment], observation_seconds=4, horizons=(0.5,)),
        {"take": stream},
        data_root=tmp_path,
        body_pose_dir=tmp_path / "missing-body",
        camera_pose_dir=tmp_path / "missing-camera",
    )[0]
    sample = replace(sample, tracked_pose=pose_path, pose_track_key="train:take:0000:7")

    def video_reader(_path: str | Path, timestamps: tuple[float, ...]):
        return torch.ones(len(timestamps), 3, 16, 16), torch.ones(
            len(timestamps), dtype=torch.bool
        )

    dataset = EgoExo4DAnticipationDataset(
        [sample],
        label_mapping={1: 0},
        class_text_embeddings=torch.ones(1, 2),
        num_classes=1,
        observation_frames=4,
        model_fps=1,
        teacher_fps=1,
        source_pose_fps=1,
        scout_frames=2,
        video_reader=video_reader,
    )

    item = dataset[0]

    assert item["tracked_pose"].shape == (4, 17, 3)
    assert item["tracked_pose"][..., 2].eq(0.9).all()
    assert not item["future_pose2d_valid"].any()
    assert not item["future_pose3d_valid"].any()
