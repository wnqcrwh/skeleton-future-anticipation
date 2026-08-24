import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from skeleton_future_anticipation import TakeStreams
from skeleton_future_anticipation.training import (
    EpochWeightedAnnotationSampler,
    _build_samples,
    _class_counts,
    _save_checkpoint,
    _sqrt_inverse_frequency_weights,
    _validate_resume_arguments,
    _validate_train_class_coverage,
    deterministic_seed,
    move_batch_to_device,
    run_epoch,
    select_device,
)


def test_annotation_sampler_is_epoch_and_rank_deterministic() -> None:
    weights = torch.tensor([0.5, 0.5, 1.0], dtype=torch.float64)
    first = EpochWeightedAnnotationSampler(weights, 20, 7, 0, 2)
    same = EpochWeightedAnnotationSampler(weights, 20, 7, 0, 2)
    other_rank = EpochWeightedAnnotationSampler(weights, 20, 7, 1, 2)
    assert list(first) == list(same)
    assert list(first) != list(other_rank)
    first.set_epoch(1)
    assert list(first) != list(same)
    assert len(first) == 20
    assert deterministic_seed(7, 1, 0, "sampler") != deterministic_seed(7, 1, 0, "model_rng")


class TinyExperimentModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(num_classes=3)
        self.projection = nn.Linear(1, 3)

    def forward(
        self,
        exo_video: torch.Tensor,
        _tracked_pose: torch.Tensor,
        _horizon: torch.Tensor,
        _future_ego_video: torch.Tensor,
        _future_ego_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return {"logits": self.projection(exo_video[:, :1])}


class TinyExperimentLoss(nn.Module):
    def forward(
        self, outputs: dict[str, torch.Tensor], targets: torch.Tensor, **_kwargs
    ) -> dict[str, torch.Tensor]:
        loss = nn.functional.cross_entropy(outputs["logits"], targets)
        return {"loss": loss, "semantic": loss}


def sample(target: int) -> dict[str, torch.Tensor]:
    return {
        "exo_video": torch.tensor([float(target)]),
        "tracked_pose": torch.zeros(1),
        "horizon": torch.ones(1),
        "future_ego_video": torch.zeros(1),
        "future_ego_valid": torch.ones(1, dtype=torch.bool),
        "target": torch.tensor(target),
        "future_pose3d": torch.zeros(1),
        "future_pose3d_valid": torch.ones(1, dtype=torch.bool),
        "future_pose3d_boundary_index": torch.tensor(0),
        "future_pose3d_search_start_index": torch.tensor(0),
        "future_pose2d": torch.zeros(1),
        "future_pose2d_valid": torch.ones(1, dtype=torch.bool),
        "future_pose2d_search_start_index": torch.tensor(0),
    }


def test_training_epoch_updates_parameters_and_reports_metrics() -> None:
    model = TinyExperimentModel()
    criterion = TinyExperimentLoss()
    loader = DataLoader([sample(0), sample(1), sample(2)], batch_size=1)
    before = model.projection.weight.detach().clone()
    metrics = run_epoch(
        model,
        criterion,
        loader,
        torch.device("cpu"),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
    )
    assert not torch.equal(before, model.projection.weight)
    assert metrics["examples"] == 3
    assert 0 <= metrics["top1"] <= 1
    assert 0 <= metrics["top5"] <= 1


def test_sqrt_balanced_sampling_reduces_frequency_difference() -> None:
    labels = [0, 0, 0, 0, 1]
    assert _class_counts(labels, 3).tolist() == [4, 1, 0]
    assert _sqrt_inverse_frequency_weights(labels, 3).tolist() == [
        0.5,
        0.5,
        0.5,
        0.5,
        1.0,
    ]


def test_missing_training_classes_fail_formal_runs_but_warn_for_smoke() -> None:
    mapping = {10: 0, 20: 1, 30: 2}
    counts = _class_counts([0, 0, 2], len(mapping))
    with pytest.raises(ValueError, match=r"1 mapped classes.*20"):
        _validate_train_class_coverage(mapping, counts, smoke_run=False)
    with pytest.warns(UserWarning, match="covers 2 of 3"):
        assert _validate_train_class_coverage(mapping, counts, smoke_run=True) == [20]


def test_device_batch_helper_leaves_metadata_untouched() -> None:
    batch = {"tensor": torch.ones(1), "sample_key": ["sample"]}
    moved = move_batch_to_device(batch, select_device("cpu"))
    assert moved["tensor"].device.type == "cpu"
    assert moved["sample_key"] == ["sample"]


def test_resume_rejects_changed_training_artifacts_but_not_changed_paths() -> None:
    contract = {
        "label_mapping_sha256": "mapping",
        "prototype_sha256": "prototype",
        "train_interaction_targets_sha256": None,
        "val_interaction_targets_sha256": None,
        "horizons": [0.5, 1.0],
        "teacher_fps": 10.0,
        "train_sampling": "sqrt-balanced",
        "dinov2_model": "dinov2_vits14",
        "dinov2_source": "github",
        "data_root": "/new-machine/data",
    }
    previous = dict(contract, data_root="/old-machine/data")
    _validate_resume_arguments({"arguments": previous}, contract)
    changed = dict(contract, prototype_sha256="different")
    with pytest.raises(ValueError, match="prototype_sha256"):
        _validate_resume_arguments({"arguments": previous}, changed)
    changed = dict(contract, train_sampling="natural")
    with pytest.raises(ValueError, match="train_sampling"):
        _validate_resume_arguments({"arguments": previous}, changed)


def test_checkpoint_is_weights_only_loadable_and_contains_rng_state(tmp_path: Path) -> None:
    model = nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
    path = tmp_path / "checkpoint.pt"
    _save_checkpoint(
        path,
        epoch=0,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        best_top1=0.0,
        arguments={"prototype_sha256": "prototype"},
    )
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert isinstance(checkpoint["torch_rng_state"], torch.Tensor)
    assert isinstance(checkpoint["python_random_state"], tuple)


def test_sample_limit_is_applied_after_pose_preflight(tmp_path: Path) -> None:
    annotations = tmp_path / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "take_uid": take_uid,
                        "take_name": take_uid,
                        "scenario_name": "test",
                        "start_time": 5.0,
                        "end_time": 6.0,
                        "step_unique_id": step_id,
                        "step_name": f"step {step_id}",
                    }
                    for take_uid, step_id in (("bad", 10), ("good", 11))
                ]
            }
        ),
        encoding="utf-8",
    )
    body_dir = tmp_path / "body"
    camera_dir = tmp_path / "camera"
    body_dir.mkdir()
    camera_dir.mkdir()
    joint_names = (
        "nose",
        "left-eye",
        "right-eye",
        "left-ear",
        "right-ear",
        "left-shoulder",
        "right-shoulder",
        "left-elbow",
        "right-elbow",
        "left-wrist",
        "right-wrist",
        "left-hip",
        "right-hip",
        "left-knee",
        "right-knee",
        "left-ankle",
        "right-ankle",
    )
    valid_joint = {
        "annotation2D": {"cam02": {name: {"x": 8.0, "y": 8.0} for name in joint_names}},
        "annotation3D": {},
    }
    (body_dir / "bad.json").write_text("{}", encoding="utf-8")
    (body_dir / "good.json").write_text(
        json.dumps({str(frame): [valid_joint] for frame in range(8, 68)}),
        encoding="utf-8",
    )
    camera_payload = {
        "cam02": {"camera_intrinsics": [[1.0, 0.0, 8.0], [0.0, 1.0, 8.0], [0.0, 0.0, 1.0]]}
    }
    for take_uid in ("bad", "good"):
        (camera_dir / f"{take_uid}.json").write_text(json.dumps(camera_payload), encoding="utf-8")
        (tmp_path / f"{take_uid}-exo.mp4").touch()
        (tmp_path / f"{take_uid}-ego.mp4").touch()
    streams = {
        take_uid: TakeStreams(
            take_uid=take_uid,
            take_name=take_uid,
            best_exo_camera="cam02",
            ego_camera="aria01",
            exo_video=Path(f"{take_uid}-exo.mp4"),
            ego_video=Path(f"{take_uid}-ego.mp4"),
        )
        for take_uid in ("bad", "good")
    }
    samples, rejected = _build_samples(
        annotations,
        {10: 0, 11: 1},
        streams,
        data_root=tmp_path,
        body_pose_dir=body_dir,
        camera_pose_dir=camera_dir,
        horizons=(0.5,),
        observation_frames=60,
        model_fps=15,
        source_pose_fps=15,
        min_observation_frame_coverage=0.75,
        min_observation_joint_coverage=0.5,
        limit=1,
    )
    assert [sample.window.segment.take_uid for sample in samples] == ["good"]
    assert rejected == {"insufficient_observation_frames": 1}


def test_pose_preflight_rejects_dense_but_nearly_empty_skeletons(tmp_path: Path) -> None:
    annotations = tmp_path / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "take_uid": "take",
                        "take_name": "take",
                        "scenario_name": "test",
                        "start_time": 5.0,
                        "end_time": 6.0,
                        "step_unique_id": 10,
                        "step_name": "step",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    body_dir = tmp_path / "body"
    camera_dir = tmp_path / "camera"
    body_dir.mkdir()
    camera_dir.mkdir()
    nose_only = {
        "annotation2D": {"cam02": {"nose": {"x": 8.0, "y": 8.0}}},
        "annotation3D": {},
    }
    (body_dir / "take.json").write_text(
        json.dumps({str(frame): [nose_only] for frame in range(8, 68)}), encoding="utf-8"
    )
    (camera_dir / "take.json").write_text(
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
    (tmp_path / "take-exo.mp4").touch()
    (tmp_path / "take-ego.mp4").touch()
    streams = {
        "take": TakeStreams(
            take_uid="take",
            take_name="take",
            best_exo_camera="cam02",
            ego_camera="aria01",
            exo_video=Path("take-exo.mp4"),
            ego_video=Path("take-ego.mp4"),
        )
    }
    samples, rejected = _build_samples(
        annotations,
        {10: 0},
        streams,
        data_root=tmp_path,
        body_pose_dir=body_dir,
        camera_pose_dir=camera_dir,
        horizons=(0.5,),
        observation_frames=60,
        model_fps=15,
        source_pose_fps=15,
        min_observation_frame_coverage=0.75,
        min_observation_joint_coverage=0.5,
        limit=None,
    )
    assert samples == []
    assert rejected == {"insufficient_observation_joints": 1}
