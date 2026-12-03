from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from skeleton_future_anticipation.ego_exo4d import file_sha256
from skeleton_future_anticipation.spatial import DEFAULT_SPATIAL_FRAME_CONTRACT
from skeleton_future_anticipation.training import (
    DistributedContext,
    EpochWeightedAnnotationSampler,
    NaturalDistributedAnnotationSampler,
    StridedDistributedSampler,
    _artifact_directory_sha256,
    _class_counts,
    _dynamic_routing_alpha,
    _evaluation_dynamic_routing_alpha,
    _full_optimizer_parameters,
    _load_static_to_full_weights,
    _loss_options,
    _make_progress_callback,
    _migrate_legacy_x3d_optimizer_state,
    _persist_epoch_outputs,
    _persist_step_checkpoint,
    _resolve_autocast_dtype,
    _resolve_pinned_dinov2_repo,
    _set_x3d_trainable,
    _sqrt_inverse_frequency_weights,
    _validate_future_pose_identity_artifacts,
    _validate_prototype_collisions,
    _validate_resume_arguments,
    _validate_split_take_disjoint,
    _validate_static_to_full_transfer,
    _validate_target_metadata,
    _validate_train_class_coverage,
    _validate_val_class_coverage,
    backbone_requirements,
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
    assert deterministic_seed(7, 1, 0, "sampler") != deterministic_seed(7, 1, 0, "model_rng")


def test_natural_sampler_is_disjoint_and_validation_has_no_padding() -> None:
    rank0 = NaturalDistributedAnnotationSampler(11, 2, 7, 0, 2)
    rank1 = NaturalDistributedAnnotationSampler(11, 2, 7, 1, 2)
    first, second = list(rank0), list(rank1)
    assert len(first) == len(second) == 5
    assert set(first).isdisjoint(second)
    assert len(set(first) | set(second)) == 10
    assert len(NaturalDistributedAnnotationSampler(11, 8, 7, 0, 1)) == 11
    assert sorted(
        list(StridedDistributedSampler(5, 0, 2)) + list(StridedDistributedSampler(5, 1, 2))
    ) == list(range(5))


@pytest.mark.parametrize(
    ("ddp", "device", "cuda_count", "environment", "expected"),
    [
        ("auto", "auto", 0, {}, ("single", 1)),
        ("auto", "auto", 3, {}, ("local", 3)),
        ("auto", "cuda:2", 3, {}, ("single", 1)),
        ("auto", "auto", 0, {"WORLD_SIZE": "4"}, ("external", 4)),
    ],
)
def test_ddp_execution_mode_resolution(ddp, device, cuda_count, environment, expected) -> None:
    mode = resolve_execution_mode(
        SimpleNamespace(ddp=ddp, device=device),
        cuda_count=cuda_count,
        environment=environment,
    )
    assert (mode.kind, mode.world_size) == expected


class TinyExperimentModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(num_classes=3)
        self.projection = nn.Linear(1, 3)

    def forward(self, exo_video, _tracked_pose, _horizon):
        return {"logits": self.projection(exo_video[:, :1])}


class TinyExperimentLoss(nn.Module):
    def forward(self, outputs, targets, **_kwargs):
        loss = nn.functional.cross_entropy(outputs["logits"], targets)
        return {"loss": loss, "semantic": loss}


def sample(target: int) -> dict[str, torch.Tensor]:
    return {
        "exo_video": torch.tensor([float(target)]),
        "tracked_pose": torch.zeros(1),
        "horizon": torch.ones(1),
        "target": torch.tensor(target),
    }


def test_training_epoch_uses_only_past_batch_and_updates_parameters() -> None:
    model = TinyExperimentModel()
    loader = DataLoader([sample(0), sample(1), sample(2)], batch_size=1)
    before = model.projection.weight.detach().clone()
    metrics = run_epoch(
        model,
        TinyExperimentLoss(),
        loader,
        torch.device("cpu"),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
    )
    assert not torch.equal(before, model.projection.weight)
    assert metrics["examples"] == 3


def test_training_epoch_reports_each_completed_optimizer_batch() -> None:
    model = TinyExperimentModel()
    loader = DataLoader([sample(0), sample(1), sample(2)], batch_size=1)
    completed = []
    metrics = run_epoch(
        model,
        TinyExperimentLoss(),
        loader,
        torch.device("cpu"),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        batch_end_callback=lambda batch, metrics: completed.append((batch, metrics)),
    )
    assert [batch for batch, _ in completed] == [1, 2, 3]
    assert completed[-1][1]["running_loss"] > 0
    assert completed[-1][1]["running_top1"] == pytest.approx(metrics["top1"])


def test_progress_callback_reports_first_interval_and_final_batch(
    capsys: pytest.CaptureFixture[str],
) -> None:
    callback = _make_progress_callback(
        phase="train",
        epoch=1,
        epochs=3,
        total_batches=52,
        remaining_after_phase_batches=20,
        is_rank0=True,
    )
    assert callback is not None
    for batch in range(1, 53):
        callback(
            batch,
            {"running_loss": 1.0, "running_top1": 0.5, "running_top5": 0.75},
        )
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [record["event"] for record in records] == [
        "phase_start",
        "batch_progress",
        "batch_progress",
        "batch_progress",
        "batch_progress",
        "batch_progress",
        "batch_progress",
        "batch_progress",
    ]
    assert [record.get("completed_batches") for record in records] == [
        None,
        1,
        10,
        20,
        30,
        40,
        50,
        52,
    ]
    assert records[-1]["epoch"] == 2
    assert records[-1]["eta_seconds"] >= 0
    assert records[-1]["running_loss"] == 1.0
    assert "running_loss" not in records[1]
    assert all(record["running_top1"] == 0.5 for record in records[2:])


def test_sqrt_balanced_sampling_and_class_coverage_guards() -> None:
    labels = [0, 0, 0, 0, 1]
    assert _class_counts(labels, 3).tolist() == [4, 1, 0]
    assert _sqrt_inverse_frequency_weights(labels, 3).tolist() == [0.5, 0.5, 0.5, 0.5, 1.0]
    mapping = {10: 0, 20: 1, 30: 2}
    with pytest.raises(ValueError, match=r"1 mapped classes.*20"):
        _validate_train_class_coverage(mapping, _class_counts([0, 0, 2], 3), smoke_run=False)

    with pytest.warns(
        UserWarning,
        match=(
            "smoke subset contains 2 of 3 mapped classes; "
            "0 meet the formal minimum of 30 annotations"
        ),
    ):
        missing = _validate_train_class_coverage(
            mapping,
            _class_counts([0, 0, 2], 3),
            min_count=30,
            smoke_run=True,
        )
    assert missing == [10, 20, 30]

    with pytest.raises(ValueError, match=r"1 mapped classes.*20"):
        _validate_val_class_coverage(mapping, _class_counts([0, 2], 3), smoke_run=False)
    assert _validate_val_class_coverage(mapping, _class_counts([0, 2], 3), smoke_run=True) == [20]


def test_training_rejects_take_leakage_between_splits() -> None:
    def item(take_uid: str):
        return SimpleNamespace(group=SimpleNamespace(segment=SimpleNamespace(take_uid=take_uid)))

    assert _validate_split_take_disjoint([item("train")], [item("val")]) == []
    with pytest.raises(ValueError, match="take leakage.*shared"):
        _validate_split_take_disjoint([item("shared")], [item("shared")])


def test_device_batch_helper_leaves_metadata_untouched() -> None:
    batch = {"tensor": torch.ones(1), "sample_key": ["sample"]}
    moved = move_batch_to_device(batch, select_device("cpu"))
    assert moved["tensor"].device.type == "cpu"
    assert moved["sample_key"] == ["sample"]


def test_resume_rejects_changed_frozen_artifacts_but_not_paths() -> None:
    contract = {
        "label_mapping_sha256": "mapping",
        "prototype_sha256": "prototype",
        "source_pose_fps": 15.0,
        "min_root_coverage": 0.5,
        "min_median_confidence": 0.3,
        "min_active_hand_coverage": 0.1,
        "max_missing_frame_gap": 6,
        "train_sampling": "sqrt-balanced",
        "dinov2_revision": "a" * 40,
        "x3d_checkpoint_sha256": "x3d",
        "freeze_x3d_epochs": 3,
        "grad_clip": 1.0,
        "limit_train_samples": None,
        "limit_val_samples": None,
        "max_batches": None,
        "precision": "bf16",
        "experiment_variant": "full",
        "data_root": "/new/data",
    }
    previous = dict(contract, data_root="/old/data")
    _validate_resume_arguments({"arguments": previous}, contract)
    _validate_resume_arguments(
        {"arguments": dict(previous, horizons=[0.5, 1.0, 2.0, 4.0])},
        dict(contract, horizons=(0.5, 1.0, 2.0, 4.0)),
    )
    with pytest.raises(ValueError, match="prototype_sha256"):
        _validate_resume_arguments(
            {"arguments": previous}, dict(contract, prototype_sha256="different")
        )
    with pytest.raises(ValueError, match="precision"):
        _validate_resume_arguments({"arguments": previous}, dict(contract, precision="fp32"))
    for key, value in (
        ("freeze_x3d_epochs", 4),
        ("grad_clip", 0.5),
        ("limit_train_samples", 10),
        ("limit_val_samples", 10),
        ("max_batches", 1),
    ):
        with pytest.raises(ValueError, match=key):
            _validate_resume_arguments({"arguments": previous}, dict(contract, **{key: value}))

    static = dict(previous, experiment_variant="static-routing")
    _validate_resume_arguments(
        {"arguments": dict(static, static_transfer_lr=3e-4, future_branch_weight=0.5)},
        dict(static, static_transfer_lr=3e-5, future_branch_weight=0.1),
    )


def test_github_dinov2_repo_is_pinned_to_full_commit() -> None:
    revision = "a" * 40
    assert (
        _resolve_pinned_dinov2_repo("facebookresearch/dinov2", "github", revision)
        == f"facebookresearch/dinov2:{revision}"
    )
    with pytest.raises(ValueError, match="full 40-character"):
        _resolve_pinned_dinov2_repo("facebookresearch/dinov2", "github", "main")


def test_precision_and_baseline_loss_contracts() -> None:
    assert _resolve_autocast_dtype("fp32", torch.device("cpu")) is None
    assert _resolve_autocast_dtype("bf16", torch.device("cpu")) is torch.bfloat16
    options = _loss_options("rgb-only", 0.0)
    assert options["future_branch_weight"] == 0
    assert options["smoothness_weight"] == 0
    assert options["transition_weight"] == 0
    assert _loss_options("full", 0.0)["transition_weight"] == 0.1
    assert _loss_options("full", 0.0)["future_branch_weight"] == 0.1
    with pytest.raises(ValueError, match="does not support grounding"):
        _loss_options("skeleton-only", 0.1)
    with pytest.raises(ValueError, match="trajectory"):
        _loss_options("rgb-only", 0.0, trajectory_weight=0.2)


def test_full_optimizer_separates_dynamic_static_and_x3d_parameters() -> None:
    class LocalVideo(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Linear(2, 2)
            self.output_projection = nn.Linear(2, 2)

    class FullModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.local_video_encoder = LocalVideo()
            self.skeleton_encoder = nn.Linear(2, 2)
            self.future_transition = nn.Linear(2, 2)

    model = FullModel()
    dynamic, static, x3d = _full_optimizer_parameters(model)
    assert {id(parameter) for parameter in dynamic} == {
        id(parameter) for parameter in model.future_transition.parameters()
    }
    assert {id(parameter) for parameter in x3d} == {
        id(parameter) for parameter in model.local_video_encoder.backbone.parameters()
    }
    assert {id(parameter) for parameter in static} == {
        id(parameter) for parameter in model.skeleton_encoder.parameters()
    } | {id(parameter) for parameter in model.local_video_encoder.output_projection.parameters()}


def test_dynamic_routing_schedule_has_two_static_epochs_and_two_step_ramp() -> None:
    assert [_dynamic_routing_alpha(epoch, 2, 2) for epoch in range(5)] == [
        0.0,
        0.0,
        0.5,
        1.0,
        1.0,
    ]


def test_evaluation_routing_restores_static_and_partial_epoch_state() -> None:
    arguments = {
        "static_routing_warmup_epochs": 0,
        "dynamic_routing_ramp_epochs": 4,
    }
    completed = {"epoch": 0, "arguments": arguments, "progress": None}
    partial = {
        "epoch": 0,
        "arguments": arguments,
        "progress": {"partial_epoch": 1, "batches_completed": 50},
    }

    assert _evaluation_dynamic_routing_alpha(completed, "static-routing", None) == 0.0
    assert _evaluation_dynamic_routing_alpha(completed, "full", None) == 0.25
    assert _evaluation_dynamic_routing_alpha(partial, "full", None) == 0.5
    assert _evaluation_dynamic_routing_alpha(partial, "full", 0.0) == 0.0


def test_future_pose_identity_sidecar_is_required_and_frozen(tmp_path: Path) -> None:
    core = tmp_path / "core.npz"
    core.write_bytes(b"frozen core")
    directory = tmp_path / "future"
    directory.mkdir()
    artifact = directory / "take.npz"
    artifact.write_bytes(b"future teacher")
    sidecar = artifact.with_suffix(".npz.json")
    sidecar.write_text(
        json.dumps(
            {
                "artifact_sha256": file_sha256(artifact),
                "take_uid": "take",
                "passed": True,
                "future_teacher_passed": True,
                "quality_profile": "future_teacher_v1",
                "identity_anchor_artifact_sha256": file_sha256(core),
                "intervals_sha256": "a" * 64,
                "identity_anchor_qc": {
                    "passed": True,
                    "intervals": [
                        {
                            "passed": True,
                            "matched_anchor_frames": 5,
                            "median_bbox_iou": 0.9,
                            "median_normalized_pose_distance": 0.01,
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    segment = SimpleNamespace(take_uid="take")
    sample = SimpleNamespace(
        horizons=(
            SimpleNamespace(
                window=SimpleNamespace(segment=segment),
                tracked_pose=core,
                tracked_pose_sha256=file_sha256(core),
            ),
        )
    )

    summary = _validate_future_pose_identity_artifacts([sample], directory)
    assert summary == {
        "identity_anchored_artifacts": 1,
        "intervals_sha256": "a" * 64,
    }
    first_hash = _artifact_directory_sha256(directory)
    assert first_hash is not None

    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    metadata["identity_anchor_qc"]["passed"] = False
    sidecar.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="identity provenance"):
        _validate_future_pose_identity_artifacts([sample], directory)

    metadata["identity_anchor_qc"]["passed"] = True
    metadata["passed"] = False
    sidecar.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="identity provenance"):
        _validate_future_pose_identity_artifacts([sample], directory)
    _artifact_directory_sha256.cache_clear()
    assert _artifact_directory_sha256(directory) != first_hash


def test_completed_static_epoch_can_start_a_fresh_full_routing_run() -> None:
    previous = {
        "experiment_variant": "static-routing",
        "static_routing_warmup_epochs": 0,
        "dynamic_routing_ramp_epochs": 0,
        "freeze_x3d_epochs": 1,
        "horizons": [0.5, 1.0, 2.0, 4.0],
    }
    current = {
        **previous,
        "experiment_variant": "full",
        "static_routing_warmup_epochs": 2,
        "dynamic_routing_ramp_epochs": 2,
        "horizons": (0.5, 1.0, 2.0, 4.0),
    }
    checkpoint = {"epoch": 1, "arguments": previous}
    _validate_static_to_full_transfer(checkpoint, current)
    _validate_static_to_full_transfer(checkpoint, {**current, "freeze_x3d_epochs": 0, "lr": 6e-4})
    with pytest.raises(ValueError, match="completed epoch"):
        _validate_static_to_full_transfer({**checkpoint, "progress": {"batch": 10}}, current)
    with pytest.raises(ValueError, match="horizons"):
        _validate_static_to_full_transfer(checkpoint, {**current, "horizons": (0.5, 1.0, 2.0, 3.0)})


def test_static_transfer_loads_only_the_trained_allowlist() -> None:
    class TransferFixture(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("class_text_embeddings", torch.zeros(2, 3))
            self.scene_encoder = nn.Linear(3, 3)
            self.future_transition = nn.Linear(3, 3)
            self.transition_fusion = nn.Linear(3, 3)
            self.body_route_horizon = nn.Linear(3, 3)

    source = TransferFixture()
    with torch.no_grad():
        for value in source.state_dict().values():
            value.fill_(1)
    target = TransferFixture()
    dynamic_before = target.future_transition.weight.detach().clone()
    transferred = _load_static_to_full_weights(target, source.state_dict())

    assert set(transferred) == {
        "class_text_embeddings",
        "scene_encoder.bias",
        "scene_encoder.weight",
    }
    assert torch.equal(target.scene_encoder.weight, torch.ones_like(target.scene_encoder.weight))
    assert torch.equal(target.future_transition.weight, dynamic_before)
    assert not torch.equal(target.future_transition.weight, source.future_transition.weight)


def test_ablation_variants_only_load_backbones_they_use() -> None:
    assert backbone_requirements("full") == (True, True)
    assert backbone_requirements("static-routing") == (True, True)
    assert backbone_requirements("body-only") == (True, True)
    assert backbone_requirements("rgb-only") == (False, True)
    assert backbone_requirements("skeleton-only") == (False, False)


def test_x3d_freeze_changes_requires_grad_instead_of_discarding_gradients() -> None:
    model = nn.Module()
    model.local_video_encoder = nn.Module()
    model.local_video_encoder.backbone = nn.Linear(2, 2)
    model.local_video_encoder.output_projection = nn.Linear(2, 2)
    context = DistributedContext(0, 0, 1, torch.device("cpu"), False)
    model = _set_x3d_trainable(model, False, context)
    assert not any(
        parameter.requires_grad for parameter in model.local_video_encoder.backbone.parameters()
    )
    assert all(
        parameter.requires_grad
        for parameter in model.local_video_encoder.output_projection.parameters()
    )
    model = _set_x3d_trainable(model, True, context)
    assert all(parameter.requires_grad for parameter in model.local_video_encoder.parameters())


def test_legacy_x3d_optimizer_state_moves_projection_into_main_group() -> None:
    state = {
        "state": {0: {"step": 1}},
        "param_groups": [
            {"params": [0, 1], "lr": 3e-4},
            {"params": [2, 3, 4, 5], "lr": 3e-5},
        ],
    }
    migrated = _migrate_legacy_x3d_optimizer_state(state, 2)
    assert migrated["param_groups"][0]["params"] == [0, 1, 4, 5]
    assert migrated["param_groups"][1]["params"] == [2, 3]
    assert state["param_groups"][1]["params"] == [2, 3, 4, 5]

    skeleton_only_state = {
        "state": {0: {"step": 1}},
        "param_groups": [{"params": [0], "lr": 3e-4}],
    }
    assert _migrate_legacy_x3d_optimizer_state(skeleton_only_state, 0) is skeleton_only_state


def test_validation_grounding_metadata_uses_frozen_split_and_contract() -> None:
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


def test_exact_text_prototype_collision_blocks_training() -> None:
    prototypes = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="indistinguishable"):
        _validate_prototype_collisions(
            prototypes,
            {10: 0, 20: 1, 30: 2},
            {0: ("open",), 1: ("close",), 2: ("pour",)},
        )


def _persist_epoch(
    output_dir: Path, epoch: int, *, is_rank0: bool = True, is_best: bool = False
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
        arguments={"prototype_sha256": "prototype"},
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
    assert (
        torch.load(tmp_path / "checkpoints/epoch_001.pt", map_location="cpu", weights_only=True)[
            "epoch"
        ]
        == 0
    )
    assert (
        torch.load(tmp_path / "checkpoints/epoch_002.pt", map_location="cpu", weights_only=True)[
            "epoch"
        ]
        == 1
    )
    assert [record["epoch"] for record in records] == [0, 1]


def test_step_checkpoint_rolls_latest_only_at_configured_interval(tmp_path: Path) -> None:
    model = nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
    common = {
        "output_dir": tmp_path,
        "is_rank0": True,
        "epoch": 2,
        "every_batches": 100,
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "best_top1": 0.5,
        "arguments": {"prototype_sha256": "prototype"},
    }
    _persist_step_checkpoint(batch_in_epoch=99, **common)
    assert not (tmp_path / "latest.pt").exists()
    _persist_step_checkpoint(batch_in_epoch=100, **common)
    latest = torch.load(tmp_path / "latest.pt", map_location="cpu", weights_only=True)
    assert latest["epoch"] == 1
    assert latest["progress"] == {"partial_epoch": 2, "batches_completed": 100}
