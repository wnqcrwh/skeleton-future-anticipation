import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from skeleton_future_anticipation import TakeStreams
from skeleton_future_anticipation.spatial import DEFAULT_SPATIAL_FRAME_CONTRACT
from skeleton_future_anticipation.training import (
    EpochWeightedAnnotationSampler,
    NaturalDistributedAnnotationSampler,
    StridedDistributedSampler,
    _build_samples,
    _class_counts,
    _persist_epoch_outputs,
    _resolve_pinned_dinov2_repo,
    _save_checkpoint,
    _sqrt_inverse_frequency_weights,
    _validate_prototype_collisions,
    _validate_resume_arguments,
    _validate_target_metadata,
    _validate_train_class_coverage,
    deterministic_seed,
    move_batch_to_device,
    resolve_execution_mode,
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


def test_natural_sampler_uses_one_disjoint_truncated_global_permutation() -> None:
    rank0 = NaturalDistributedAnnotationSampler(11, 2, 7, 0, 2)
    rank1 = NaturalDistributedAnnotationSampler(11, 2, 7, 1, 2)
    first = list(rank0)
    second = list(rank1)
    assert len(first) == len(second) == 4
    assert set(first).isdisjoint(second)
    assert len(set(first + second)) == 8
    assert first == list(NaturalDistributedAnnotationSampler(11, 2, 7, 0, 2))
    rank0.set_epoch(1)
    assert list(rank0) != first


def test_uneven_validation_partition_has_no_padding_or_duplicates() -> None:
    rank0 = list(StridedDistributedSampler(5, 0, 2))
    rank1 = list(StridedDistributedSampler(5, 1, 2))
    assert rank0 == [0, 2, 4]
    assert rank1 == [1, 3]
    assert sorted(rank0 + rank1) == list(range(5))


@pytest.mark.parametrize(
    ("ddp", "device", "cuda_count", "environment", "expected"),
    [
        ("auto", "auto", 0, {}, ("single", 1)),
        ("auto", "auto", 1, {}, ("single", 1)),
        ("auto", "auto", 3, {}, ("local", 3)),
        ("auto", "cuda:2", 3, {}, ("single", 1)),
        ("on", "auto", 3, {}, ("local", 3)),
        ("auto", "auto", 0, {"WORLD_SIZE": "4"}, ("external", 4)),
    ],
)
def test_ddp_execution_mode_resolution(
    ddp: str,
    device: str,
    cuda_count: int,
    environment: dict[str, str],
    expected: tuple[str, int],
) -> None:
    mode = resolve_execution_mode(
        SimpleNamespace(ddp=ddp, device=device),
        cuda_count=cuda_count,
        environment=environment,
    )
    assert (mode.kind, mode.world_size) == expected


def test_ddp_on_and_external_off_reject_invalid_modes() -> None:
    with pytest.raises(ValueError, match="at least two"):
        resolve_execution_mode(
            SimpleNamespace(ddp="on", device="auto"), cuda_count=1, environment={}
        )
    with pytest.raises(ValueError, match="external"):
        resolve_execution_mode(
            SimpleNamespace(ddp="off", device="auto"),
            cuda_count=2,
            environment={"WORLD_SIZE": "2"},
        )
    with pytest.raises(ValueError, match="explicit CUDA"):
        resolve_execution_mode(
            SimpleNamespace(ddp="on", device="cuda:2"),
            cuda_count=3,
            environment={"WORLD_SIZE": "3"},
        )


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

    imbalanced = [0] * 100 + [1] * 25
    sampler = EpochWeightedAnnotationSampler(
        _sqrt_inverse_frequency_weights(imbalanced, 2), 20_000, 7, 0, 1
    )
    sampled = torch.tensor([imbalanced[index] for index in sampler])
    counts = torch.bincount(sampled, minlength=2)
    assert 1.8 < counts[0] / counts[1] < 2.2


def test_missing_training_classes_fail_formal_runs_but_warn_for_smoke() -> None:
    mapping = {10: 0, 20: 1, 30: 2}
    counts = _class_counts([0, 0, 2], len(mapping))
    with pytest.raises(ValueError, match=r"1 mapped classes.*20"):
        _validate_train_class_coverage(mapping, counts, smoke_run=False)
    with pytest.warns(UserWarning, match="covers 2 of 3"):
        assert _validate_train_class_coverage(mapping, counts, smoke_run=True) == [20]

    with pytest.raises(ValueError, match=r"2 mapped classes.*20, 30"):
        _validate_train_class_coverage(mapping, counts, min_count=2, smoke_run=False)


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
        "dinov2_revision": "a" * 40,
        "train_calibration_manifest_sha256": "train-calibration",
        "val_calibration_manifest_sha256": "val-calibration",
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
    changed = dict(contract, dinov2_revision="b" * 40)
    with pytest.raises(ValueError, match="dinov2_revision"):
        _validate_resume_arguments({"arguments": previous}, changed)


def test_github_dinov2_repo_is_pinned_to_full_commit() -> None:
    revision = "a" * 40
    assert (
        _resolve_pinned_dinov2_repo("facebookresearch/dinov2", "github", revision)
        == f"facebookresearch/dinov2:{revision}"
    )
    with pytest.raises(ValueError, match="full 40-character"):
        _resolve_pinned_dinov2_repo("facebookresearch/dinov2", "github", "main")


def test_validation_grounding_metadata_uses_val_split() -> None:
    contract = SimpleNamespace(to_dict=lambda: {"contract": "fixed"})
    config = SimpleNamespace(observation_frames=60, fps=15, scout_frames=4)
    metadata = {
        "mapping_sha256": "mapping",
        "annotations_sha256": "annotations",
        "takes_sha256": "takes",
        "usable_manifest_sha256": "manifest",
        "calibration_manifest_sha256": "calibration",
        "preflight_contract": contract.to_dict(),
        "spatial_frame_contract": DEFAULT_SPATIAL_FRAME_CONTRACT.to_dict(),
        "split": "val",
        "observation_frames": 60,
        "model_fps": 15.0,
        "scout_frames": 4,
        "patch_size": 14,
        "horizons": [0.5, 1.0, 2.0, 4.0],
    }
    _validate_target_metadata(
        metadata,
        mapping_sha256="mapping",
        annotations_sha256="annotations",
        takes_sha256="takes",
        usable_manifest_sha256="manifest",
        calibration_manifest_sha256="calibration",
        contract=contract,
        config=config,
        horizons=(0.5, 1.0, 2.0, 4.0),
        split="val",
        display_name="validation",
    )


def test_exact_text_prototype_collision_blocks_formal_training() -> None:
    prototypes = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="indistinguishable"):
        _validate_prototype_collisions(
            prototypes,
            {10: 0, 20: 1, 30: 2},
            {0: ("open",), 1: ("close",), 2: ("pour",)},
        )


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


def _persist_epoch(
    output_dir: Path,
    epoch: int,
    *,
    is_rank0: bool = True,
    is_best: bool = False,
    argument_marker: str = "prototype",
) -> None:
    model = nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
    _persist_epoch_outputs(
        output_dir,
        is_rank0=is_rank0,
        epoch=epoch,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        best_top1=0.5,
        arguments={"prototype_sha256": argument_marker},
        is_best=is_best,
        result={"epoch": epoch, "train": {"loss": 1.0}, "val": {"top1": 0.5}},
    )


def test_epoch_outputs_keep_latest_best_and_append_metrics(tmp_path: Path) -> None:
    _persist_epoch(tmp_path, 0, is_best=True)
    _persist_epoch(tmp_path, 1)

    latest = torch.load(tmp_path / "latest.pt", map_location="cpu", weights_only=True)
    best = torch.load(tmp_path / "best.pt", map_location="cpu", weights_only=True)
    records = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert latest["epoch"] == 1
    assert best["epoch"] == 0
    assert [record["epoch"] for record in records] == [0, 1]
    assert all(set(record) == {"epoch", "train", "val"} for record in records)
    assert not (tmp_path / "checkpoints").exists()
    assert not (tmp_path / "train.pid").exists()


def test_every_fifth_epoch_writes_a_permanent_full_checkpoint(tmp_path: Path) -> None:
    _persist_epoch(tmp_path, 4)
    fifth = torch.load(
        tmp_path / "checkpoints/epoch_005.pt", map_location="cpu", weights_only=True
    )
    latest = torch.load(tmp_path / "latest.pt", map_location="cpu", weights_only=True)
    assert fifth.keys() == latest.keys()
    assert fifth["epoch"] == latest["epoch"] == 4
    assert fifth["arguments"] == latest["arguments"]

    _persist_epoch(tmp_path, 9)
    assert (tmp_path / "checkpoints/epoch_010.pt").is_file()


def test_metrics_resume_appends_without_truncating(tmp_path: Path) -> None:
    _persist_epoch(tmp_path, 0)
    _persist_epoch(tmp_path, 1)

    records = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [record["epoch"] for record in records] == [0, 1]


def test_duplicate_epoch_fails_before_modifying_any_output(tmp_path: Path) -> None:
    _persist_epoch(tmp_path, 0, is_best=True)
    paths = (tmp_path / "latest.pt", tmp_path / "best.pt", tmp_path / "metrics.jsonl")
    before = {path: path.read_bytes() for path in paths}

    with pytest.raises(ValueError, match="already contains epoch 0"):
        _persist_epoch(tmp_path, 0, is_best=True, argument_marker="different")

    assert {path: path.read_bytes() for path in paths} == before
    assert not (tmp_path / "checkpoints").exists()


def test_nonzero_rank_writes_no_epoch_outputs(tmp_path: Path) -> None:
    output_dir = tmp_path / "rank1"
    _persist_epoch(output_dir, 4, is_rank0=False, is_best=True)
    assert not output_dir.exists()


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

    part_aware_samples, part_aware_rejected = _build_samples(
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
        pose_filter_mode="part-aware",
        part_thresholds={"frame_any_joint_coverage": 1.0},
    )
    assert len(part_aware_samples) == 1
    assert part_aware_rejected == {}
