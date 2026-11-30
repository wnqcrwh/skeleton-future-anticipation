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
    EXTERNAL_POSE_FORMAT_VERSION,
    external_pose_passes,
    external_pose_quality,
    load_wholebody_track,
)
from skeleton_future_anticipation.spatial import DEFAULT_SPATIAL_FRAME_CONTRACT


def _write_track(
    path: Path,
    *,
    frame_ids: np.ndarray | None = None,
    source_fps: float = 15.0,
    image_size: tuple[int, int] = (101, 201),
) -> None:
    frame_ids = np.arange(4, dtype=np.int64) if frame_ids is None else frame_ids
    height, width = image_size
    center_x = (width - 1) / 2
    center_y = (height - 1) / 2
    x_offset = max(1.0, 0.1 * width)
    y_offset = max(1.0, 0.1 * height)
    keypoints = np.zeros((len(frame_ids), 133, 2), dtype=np.float32)
    keypoints[...] = (center_x, center_y)
    keypoints[:, 5] = (center_x - x_offset, center_y)
    keypoints[:, 6] = (center_x + x_offset, center_y)
    keypoints[:, 11] = (center_x - x_offset, center_y + y_offset)
    keypoints[:, 12] = (center_x + x_offset, center_y + y_offset)
    scores = np.full((len(frame_ids), 133), 0.9, dtype=np.float32)
    bboxes = np.tile(
        np.asarray(
            (
                center_x - 2 * x_offset,
                center_y - 2 * y_offset,
                center_x + 2 * x_offset,
                center_y + 2 * y_offset,
            ),
            dtype=np.float32,
        ),
        (len(frame_ids), 1),
    )
    np.savez_compressed(
        path,
        format_version=np.asarray(EXTERNAL_POSE_FORMAT_VERSION, dtype=np.int64),
        frame_ids=frame_ids,
        source_fps=np.asarray(source_fps, dtype=np.float64),
        image_size=np.asarray(image_size, dtype=np.int64),
        keypoints=keypoints,
        scores=scores,
        bboxes=bboxes,
        bbox_scores=np.full(len(frame_ids), 0.9, dtype=np.float32),
        link_scores=np.asarray([0, *([0.9] * (len(frame_ids) - 1))], dtype=np.float32),
    )


def test_wholebody_track_preserves_all_133_points_including_42_hands(tmp_path: Path) -> None:
    path = tmp_path / "track.npz"
    _write_track(path, frame_ids=np.arange(30, 34), source_fps=30)

    pose = load_wholebody_track(
        path,
        (1.0, 31 / 30),
        source_fps=30,
        image_size=(101, 201),
    )

    assert pose.values.shape == (2, 133, 3)
    assert pose.valid.all()
    assert pose.values[:, 91:133, 2].eq(0.9).all()
    assert pose.source_frames == (30, 31)


def test_wholebody_track_rejects_non_finite_artifacts(tmp_path: Path) -> None:
    path = tmp_path / "track.npz"
    _write_track(path)
    with np.load(path, allow_pickle=False) as artifact:
        arrays = {name: artifact[name] for name in artifact.files}
    arrays["keypoints"][0, 0, 0] = np.nan
    np.savez_compressed(path, **arrays)

    with pytest.raises(ValueError, match="finite"):
        load_wholebody_track(path, (0.0,), source_fps=15, image_size=(101, 201))


def test_wholebody_track_masks_frames_with_multiple_impossible_body_bones(
    tmp_path: Path,
) -> None:
    path = tmp_path / "track.npz"
    _write_track(path)
    with np.load(path, allow_pickle=False) as artifact:
        arrays = {name: artifact[name] for name in artifact.files}
    arrays["keypoints"][0, 9] = (0, 50)
    arrays["keypoints"][0, 10] = (200, 50)
    np.savez_compressed(path, **arrays)

    pose = load_wholebody_track(
        path,
        (0.0, 1 / 15),
        source_fps=15,
        image_size=(101, 201),
    )

    assert not pose.valid[0].any()
    assert pose.valid[1].all()


def test_external_pose_quality_requires_active_hand_coverage() -> None:
    values = torch.zeros(8, 133, 3)
    values[..., 2] = 0.8
    values[:, 5, 0], values[:, 6, 0] = -0.2, 0.2
    values[:, 11, 0], values[:, 12, 0] = -0.15, 0.15
    valid = torch.ones(8, 133, dtype=torch.bool)
    pose = SampledPose(values, valid, tuple(range(8)))

    metrics = external_pose_quality(pose)

    assert metrics["left_hand_joint_coverage"] == 1
    assert metrics["right_hand_joint_coverage"] == 1
    assert metrics["normalized_median_jitter"] == 0
    assert external_pose_passes(pose)
    valid[:, 91:133] = False
    assert not external_pose_passes(SampledPose(values, valid, tuple(range(8))))


def test_external_pose_quality_ignores_dense_face_landmarks() -> None:
    values = torch.zeros(8, 133, 3)
    values[:, 23:91, 2] = 0.9
    valid = torch.zeros(8, 133, dtype=torch.bool)
    valid[:, 23:91] = True
    pose = SampledPose(values, valid, tuple(range(8)))

    metrics = external_pose_quality(pose)

    assert metrics["frame_any_joint_coverage"] == 0
    assert metrics["reliable_body_frame_coverage"] == 0
    assert metrics["overall_joint_coverage"] == 0
    assert metrics["median_confidence"] == 0
    assert not external_pose_passes(pose)


def test_external_pose_frame_coverage_requires_bilateral_body_anchor() -> None:
    values = torch.zeros(8, 133, 3)
    values[..., 2] = 0.9
    valid = torch.zeros(8, 133, dtype=torch.bool)
    valid[:, 9] = True
    valid[:, 91:112] = True
    pose = SampledPose(values, valid, tuple(range(8)))

    metrics = external_pose_quality(pose)

    assert metrics["frame_any_joint_coverage"] == 1
    assert metrics["reliable_body_frame_coverage"] == 0
    assert metrics["max_missing_frame_gap"] == 8
    assert not external_pose_passes(
        pose,
        min_joint_coverage=0,
        min_root_coverage=0,
        min_active_hand_coverage=0,
        max_missing_frame_gap=8,
    )


def test_v5_manifest_requires_external_pose_provenance(tmp_path: Path) -> None:
    pose_path = tmp_path / "track.npz"
    _write_track(pose_path)
    contract = CorePreflightContract(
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
        min_usable_annotation_count=25,
    )
    manifest = tmp_path / "manifest.json"
    payload = {
        "metadata": {
            "format_version": 5,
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
                "pose_track_key": "rtmw:take",
                "tracked_pose_sha256": file_sha256(pose_path),
            }
        ],
    }
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    _, entries = load_usable_annotation_manifest(manifest)
    assert entries[0].pose_track_key == "rtmw:take"

    payload["entries"][0]["tracked_pose_path"] = None
    payload["entries"][0]["pose_track_key"] = None
    payload["entries"][0]["tracked_pose_sha256"] = None
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="required"):
        load_usable_annotation_manifest(manifest)


def test_dataset_returns_only_past_wholebody133_inputs(tmp_path: Path) -> None:
    pose_path = tmp_path / "track.npz"
    _write_track(pose_path, frame_ids=np.arange(7), source_fps=1, image_size=(16, 16))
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
    )[0]
    sample = replace(
        sample,
        tracked_pose=pose_path,
        pose_track_key="rtmw:take",
        tracked_pose_sha256=file_sha256(pose_path),
    )

    def video_reader(_path: str | Path, timestamps: tuple[float, ...]):
        return torch.ones(len(timestamps), 3, 16, 16), torch.ones(len(timestamps), dtype=torch.bool)

    dataset = EgoExo4DAnticipationDataset(
        [sample],
        label_mapping={1: 0},
        class_text_embeddings=torch.ones(1, 2),
        num_classes=1,
        observation_frames=4,
        model_fps=1,
        source_pose_fps=1,
        scout_frames=2,
        video_reader=video_reader,
    )

    item = dataset[0]

    assert item["tracked_pose"].shape == (4, 133, 3)
    assert item["tracked_pose"][..., 2].eq(0.9).all()
    assert set(item) == {
        "sample_key",
        "exo_video",
        "tracked_pose",
        "scene_patch_valid",
        "horizon",
        "target",
    }
