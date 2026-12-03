from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.ego_exo4d_probe.calibrate_trajectory_scale import (
    _train_future_artifact_sha256,
    _trajectory_records,
    constant_last_pose,
    trajectory_scale_statistics,
)
from skeleton_future_anticipation.ego_exo4d import (
    REQUIRED_HORIZONS,
    EgoExo4DAnticipationDataset,
    KeystepSegment,
    TakeStreams,
    build_annotation_groups,
    build_annotation_sample_manifest,
    build_anticipation_windows,
)
from skeleton_future_anticipation.losses import part_balanced_trajectory_statistics
from skeleton_future_anticipation.parts import WHOLEBODY133_ROUTING_JOINTS


def _write_track(path: Path, frame_ids: np.ndarray, x: float) -> None:
    keypoints = np.full((len(frame_ids), 133, 2), (x, 2.0), dtype=np.float32)
    np.savez_compressed(
        path,
        format_version=np.asarray(2, dtype=np.int64),
        frame_ids=frame_ids,
        source_fps=np.asarray(2.0),
        image_size=np.asarray((4, 4)),
        keypoints=keypoints,
        scores=np.ones((len(frame_ids), 133), dtype=np.float32),
        bboxes=np.tile(np.asarray((0, 0, 3, 3), dtype=np.float32), (len(frame_ids), 1)),
        bbox_scores=np.ones(len(frame_ids), dtype=np.float32),
        link_scores=np.ones(len(frame_ids), dtype=np.float32),
    )


def _annotation(tmp_path: Path):
    segment = KeystepSegment(
        take_uid="take",
        take_name="take",
        scenario="assembly",
        start_time=10,
        end_time=10.75,
        step_unique_id=7,
        label_id=0,
        step_name="pick object",
    )
    group = build_annotation_groups(
        build_anticipation_windows([segment], observation_seconds=2, horizons=REQUIRED_HORIZONS)
    )[0]
    stream = TakeStreams(
        "take", "take", "cam01", "aria01", tmp_path / "video.mp4", tmp_path / "ego.mp4"
    )
    return build_annotation_sample_manifest([group], {"take": stream}, data_root=tmp_path)[0]


def test_pose_only_records_use_exact_teacher_mask_without_decoding_rgb(tmp_path: Path) -> None:
    core_pose = tmp_path / "take.npz"
    future_dir = tmp_path / "future"
    future_dir.mkdir()
    _write_track(core_pose, np.arange(21, dtype=np.int64), 1.0)
    _write_track(future_dir / "take.npz", np.asarray((21,), dtype=np.int64), 2.0)
    item = _annotation(tmp_path)
    item = replace(
        item,
        horizons=tuple(replace(sample, tracked_pose=core_pose) for sample in item.horizons),
    )

    def fail_if_rgb_is_read(*_args, **_kwargs):
        raise AssertionError("trajectory calibration must not decode RGB")

    dataset = EgoExo4DAnticipationDataset(
        [item],
        label_mapping={7: 0},
        class_text_embeddings=torch.ones(1, 1),
        num_classes=1,
        future_pose_dir=future_dir,
        observation_frames=2,
        model_fps=1,
        source_pose_fps=2,
        video_reader=fail_if_rgb_is_read,
    )
    records = list(_trajectory_records(dataset, item))

    assert len(records) == 4
    assert records[0][0].shape == (2, 133, 3)
    assert records[0][1].shape == (15, 133, 2)
    assert records[0][2].shape == (15, 133)
    assert records[0][2][0, list(WHOLEBODY133_ROUTING_JOINTS)].all()
    assert not records[0][2][-1].any()


def test_trajectory_scale_is_global_part_balanced_sum_over_count() -> None:
    tracked = torch.zeros(2, 133, 3)
    tracked[-1, list(WHOLEBODY133_ROUTING_JOINTS), :2] = 0.25
    tracked[-1, list(WHOLEBODY133_ROUTING_JOINTS), 2] = 1
    valid = torch.zeros(3, 133, dtype=torch.bool)
    valid[:, list(WHOLEBODY133_ROUTING_JOINTS)] = True
    target = torch.zeros(3, 133, 2)
    prediction = constant_last_pose(tracked, transition_steps=3, min_pose_confidence=0.2)
    expected_sum, expected_count = part_balanced_trajectory_statistics(
        prediction[None].double(), target[None].double(), valid[None], beta=0.05
    )

    result = trajectory_scale_statistics(
        [(tracked, target, valid), (tracked, target, valid)],
        beta=0.05,
        transition_steps=3,
        min_pose_confidence=0.2,
    )

    assert result["horizon_windows"] == 2
    assert result["trajectory_sum"] == pytest.approx(2 * float(expected_sum))
    assert result["trajectory_count"] == 2 * int(expected_count)
    assert result["trajectory_scale"] == pytest.approx(float(expected_sum / expected_count))


def test_train_future_hash_ignores_unreferenced_validation_artifacts(tmp_path: Path) -> None:
    future_dir = tmp_path / "future"
    future_dir.mkdir()
    (future_dir / "take.npz").write_bytes(b"train")
    (future_dir / "take.npz.json").write_bytes(b"train-sidecar")
    item = _annotation(tmp_path)

    first_hash, artifacts = _train_future_artifact_sha256(future_dir, [item])
    (future_dir / "validation.npz").write_bytes(b"validation")
    (future_dir / "validation.npz.json").write_bytes(b"validation-sidecar")
    second_hash, second_artifacts = _train_future_artifact_sha256(future_dir, [item])

    assert artifacts == second_artifacts == 1
    assert first_hash == second_hash
