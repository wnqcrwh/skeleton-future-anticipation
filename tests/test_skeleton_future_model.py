from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.ego_exo4d_probe.smoke_gradient_contract import (
    _validate_completed_static_checkpoint,
    _validate_smoke_initialization,
    run_gradient_contract,
)
from skeleton_future_anticipation import (
    DINOv2Encoder,
    SkeletonFutureAnticipator,
    SkeletonFutureConfig,
    SkeletonFutureLoss,
    SkeletonTransitionEncoder,
    TemporalSlice,
    X3DFeatureEncoder,
    wholebody133_parts,
)
from skeleton_future_anticipation.losses import (
    canonical_curve_statistics,
    future_transition_hazard_targets,
    part_balanced_trajectory_statistics,
    part_balanced_transition_statistics,
)
from skeleton_future_anticipation.parts import (
    WHOLEBODY133_FACE,
    WHOLEBODY133_FEET,
    WHOLEBODY133_LEFT_HAND,
    WHOLEBODY133_NUM_JOINTS,
    WHOLEBODY133_RIGHT_HAND,
    part_membership_matrix,
)


class FakeDINOv2(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_projection = nn.Conv2d(3, 32, kernel_size=8, stride=8)

    def forward_features(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        patches = self.patch_projection(images).flatten(2).transpose(1, 2)
        return {"x_norm_clstoken": patches.mean(1), "x_norm_patchtokens": patches}


def fake_x3d() -> nn.Module:
    return nn.Sequential(
        nn.Conv3d(3, 8, kernel_size=3, padding=1),
        nn.GELU(),
        nn.AdaptiveAvgPool3d(1),
        nn.Flatten(),
        nn.Linear(8, 24),
    )


class FakeX3DHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.output_pool = nn.AdaptiveAvgPool3d(1)
        self.proj = nn.Linear(192, 400)
        self.activation = nn.Softmax(dim=-1)


class FakeOfficialX3D(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList((nn.Identity(), FakeX3DHead()))


def small_model(experiment_variant: str = "full") -> SkeletonFutureAnticipator:
    config = SkeletonFutureConfig(
        num_classes=7,
        experiment_variant=experiment_variant,
        fps=4,
        skeleton_dim=32,
        visual_dim=32,
        video_dim=24,
        semantic_dim=48,
        num_heads=4,
        skeleton_layers=1,
        future_layers=1,
        future_transition_steps=6,
        scout_frames=2,
        crop_size=16,
        dropout=0.0,
        slices=(
            TemporalSlice(4, 2),
            TemporalSlice(8, 2),
            TemporalSlice(12, 3),
        ),
    )
    prototypes = torch.randn(config.num_classes, config.semantic_dim)
    return SkeletonFutureAnticipator(
        config,
        scene_encoder=DINOv2Encoder(FakeDINOv2(), patch_size=8),
        local_video_encoder=X3DFeatureEncoder(fake_x3d(), output_dim=24),
        class_text_embeddings=prototypes,
    )


def past_inputs(
    model: SkeletonFutureAnticipator, batch: int = 2
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    frames = model.config.observation_frames
    video = torch.rand(batch, frames, 3, 32, 32)
    pose = torch.zeros(batch, frames, WHOLEBODY133_NUM_JOINTS, 3)
    pose[..., 0] = torch.linspace(-0.75, 0.75, WHOLEBODY133_NUM_JOINTS)
    pose[..., 1] = torch.linspace(0.6, -0.6, WHOLEBODY133_NUM_JOINTS)
    pose[..., 2] = 0.9
    pose[:, :, 91:112, 0] += torch.linspace(0, 0.2, frames)[None, :, None]
    horizon = torch.full((batch,), 1.0)
    return video, pose, horizon


@pytest.mark.parametrize("invalid", (-0.1, 1.1, float("nan"), float("inf")))
def test_model_rejects_nonfinite_or_out_of_range_rgb(invalid: float) -> None:
    model = small_model()
    video, pose, horizon = past_inputs(model, batch=1)
    video[0, 0, 0, 0, 0] = invalid
    with pytest.raises(ValueError, match=r"finite RGB values in \[0, 1\]"):
        model(video, pose, horizon)


def test_model_clamps_tiny_rgb_interpolation_roundoff() -> None:
    model = small_model().eval()
    video, pose, horizon = past_inputs(model, batch=1)
    video[0, 0, 0, 0, 0] = 1 + 1e-7
    with torch.no_grad():
        assert model(video, pose, horizon)["logits"].shape == (1, 7)


def test_wholebody133_partition_covers_body_feet_face_and_42_hands_once() -> None:
    parts = wholebody133_parts()
    membership = part_membership_matrix(parts, WHOLEBODY133_NUM_JOINTS)

    assert membership.shape == (10, 133)
    assert torch.equal(membership.sum(dim=0), torch.ones(133))
    assert WHOLEBODY133_LEFT_HAND.stop - WHOLEBODY133_LEFT_HAND.start == 21
    assert WHOLEBODY133_RIGHT_HAND.stop - WHOLEBODY133_RIGHT_HAND.start == 21
    left_wrist = next(part for part in parts if part.name == "left_wrist")
    right_wrist = next(part for part in parts if part.name == "right_wrist")
    assert set(range(91, 112)) < set(left_wrist.joints)
    assert set(range(112, 133)) < set(right_wrist.joints)


def test_dense_face_is_masked_but_feet_remain_in_motion_routing() -> None:
    encoder = SkeletonTransitionEncoder(SkeletonFutureConfig(num_classes=2))

    assert not encoder.routing_joint_mask[WHOLEBODY133_FACE].any()
    assert encoder.routing_joint_mask[WHOLEBODY133_FEET].all()


def test_dense_face_cannot_change_future_routes_or_predictions() -> None:
    model = small_model().eval()
    video, pose, horizon = past_inputs(model, batch=1)
    changed_face = pose.clone()
    changed_face[:, :, WHOLEBODY133_FACE, :2] = torch.rand_like(
        changed_face[:, :, WHOLEBODY133_FACE, :2]
    )

    with torch.no_grad():
        reference = model(video, pose, horizon)
        changed = model(video, changed_face, horizon)

    assert not reference["future_pose2d"][:, :, WHOLEBODY133_FACE].any()
    assert torch.equal(reference["future_part_paths"], changed["future_part_paths"])
    assert torch.equal(reference["logits"], changed["logits"])


def test_missing_part_joints_do_not_pull_future_route_toward_zero() -> None:
    model = small_model("static-routing").eval()
    video, pose, horizon = past_inputs(model, batch=1)
    left_wrist = next(part for part in wholebody133_parts() if part.name == "left_wrist")
    pose[:, :, left_wrist.joints, 2] = 0
    pose[:, :, 9, :2] = torch.tensor((0.8, -0.4))
    pose[:, :, 9, 2] = 0.9

    with torch.no_grad():
        outputs = model(video, pose, horizon)

    left_wrist_index = [part.name for part in wholebody133_parts()].index("left_wrist")
    expected = torch.tensor((0.8, -0.4)).expand_as(
        outputs["future_part_paths"][0, :, left_wrist_index]
    )
    assert torch.allclose(outputs["future_part_paths"][0, :, left_wrist_index], expected)


def test_config_freezes_wholebody133_and_has_no_independent_hand_branch() -> None:
    config = SkeletonFutureConfig(num_classes=2)
    assert config.num_joints == 133
    assert not hasattr(config, "hand_refinement")
    with pytest.raises(ValueError, match="WholeBody133"):
        SkeletonFutureConfig(num_classes=2, num_joints=17)
    with pytest.raises(ValueError, match="experiment_variant"):
        SkeletonFutureConfig(num_classes=2, experiment_variant="unknown")


def test_official_x3d_s_adapter_uses_the_checkpoint_training_crop() -> None:
    backbone = FakeOfficialX3D()
    encoder = X3DFeatureEncoder.from_pytorchvideo_x3d_s(
        backbone,
        output_dim=24,
        input_fps=15,
    )
    assert encoder.clip_length == 13
    assert encoder.input_size == 160
    assert encoder.temporal_stride == 3
    assert isinstance(backbone.blocks[-1].proj, nn.Identity)
    assert backbone.blocks[-1].activation is None


def test_x3d_preprocessing_center_crops_without_distorting_aspect_ratio() -> None:
    class CapturingBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input = None

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            self.input = value.detach()
            return torch.ones(value.shape[0], 4)

    backbone = CapturingBackbone()
    encoder = X3DFeatureEncoder(
        backbone,
        output_dim=4,
        feature_dim=4,
        clip_length=2,
        input_size=4,
        temporal_stride=1,
    )
    video = torch.zeros(1, 3, 2, 4, 8)
    video[..., 2:6] = 1

    encoder(video)

    restored = backbone.input * encoder.std + encoder.mean
    assert torch.allclose(restored, torch.ones_like(restored))


def test_model_forward_is_past_only_and_emits_133_point_future_routes() -> None:
    model = small_model().eval()
    video, pose, horizon = past_inputs(model)
    with torch.no_grad():
        outputs = model(video, pose, horizon)

    assert tuple(inspect.signature(model.forward).parameters) == (
        "exo_video",
        "tracked_pose",
        "horizon",
        "scene_patch_valid",
    )
    assert outputs["logits"].shape == (2, 7)
    assert outputs["skeleton_logits"].shape == (2, 7)
    assert outputs["future_pose2d_raw"].shape == (2, 6, 133, 2)
    assert outputs["future_pose2d"].shape == (2, 6, 133, 2)
    assert outputs["future_part_paths"].shape == (2, 6, 10, 2)
    assert outputs["frame_part_weights"].shape == (2, 12, 10)
    assert outputs["tube_features"].shape == (2, 2, 24)
    assert "teacher_view" not in outputs
    assert not any(name.startswith("hand_") for name in outputs)
    assert not any("hand_" in name or "hoi_" in name for name, _ in model.named_parameters())


def test_model_rejects_old_17_point_inputs() -> None:
    model = small_model()
    video, _pose, horizon = past_inputs(model, batch=1)
    with pytest.raises(ValueError, match="133"):
        model(video, torch.zeros(1, 12, 17, 3), horizon)


def test_rgb_and_skeleton_baselines_ignore_the_excluded_modality() -> None:
    rgb_model = small_model("rgb-only").eval()
    video, pose, horizon = past_inputs(rgb_model, batch=1)
    skeleton_model = small_model("skeleton-only").eval()
    with torch.no_grad():
        rgb_reference = rgb_model(video, pose, horizon)["logits"]
        rgb_changed_pose = rgb_model(video, torch.zeros_like(pose), horizon)["logits"]
        skeleton_reference = skeleton_model(video, pose, horizon)["logits"]
        skeleton_changed_video = skeleton_model(torch.zeros_like(video), pose, horizon)["logits"]
    assert torch.equal(rgb_reference, rgb_changed_pose)
    assert torch.equal(skeleton_reference, skeleton_changed_video)


def test_body_only_and_static_routing_have_frozen_ablation_semantics() -> None:
    body_model = small_model("body-only").eval()
    video, pose, horizon = past_inputs(body_model, batch=1)
    changed_non_body = pose.clone()
    changed_non_body[:, :, 17:, :2] = torch.rand_like(changed_non_body[:, :, 17:, :2])
    static_model = small_model("static-routing").eval()
    with torch.no_grad():
        body_reference = body_model(video, pose, horizon)["logits"]
        body_changed = body_model(video, changed_non_body, horizon)["logits"]
        static_outputs = static_model(video, pose, horizon)
    assert torch.equal(body_reference, body_changed)
    assert torch.equal(
        static_outputs["future_pose2d"],
        static_outputs["future_pose2d"][:, :1].expand_as(static_outputs["future_pose2d"]),
    )


def test_full_routing_can_start_static_before_being_enabled() -> None:
    model = small_model().eval()
    model.set_dynamic_routing_alpha(0.0)
    video, pose, horizon = past_inputs(model, batch=1)
    with torch.no_grad():
        outputs = model(video, pose, horizon)
    assert torch.equal(
        outputs["future_pose2d"],
        outputs["future_pose2d"][:, :1].expand_as(outputs["future_pose2d"]),
    )
    model.set_dynamic_routing_alpha(0.5)
    assert model.dynamic_routing_alpha == 0.5
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        model.set_dynamic_routing_alpha(1.1)


def test_zero_initialized_raw_forecast_learns_while_route_stays_static() -> None:
    model = small_model().eval()
    model.set_dynamic_routing_alpha(0.0)
    video, pose, horizon = past_inputs(model, batch=1)
    with torch.no_grad():
        initial = model(video, pose, horizon)
    assert torch.equal(initial["future_pose2d_raw"], initial["future_pose2d"])

    with torch.no_grad():
        model.future_transition.pose_head[1].bias.fill_(0.1)
        changed = model(video, pose, horizon)
    assert not torch.equal(changed["future_pose2d_raw"], changed["future_pose2d"])
    assert torch.equal(changed["future_pose2d"], initial["future_pose2d"])


def test_four_horizons_remain_grouped_without_future_inputs() -> None:
    model = small_model().eval()
    video, pose, _ = past_inputs(model, batch=1)
    video = video[:, None].expand(-1, 4, -1, -1, -1, -1).contiguous()
    pose = pose[:, None].expand(-1, 4, -1, -1, -1).contiguous()
    horizon = torch.tensor([[0.5, 1.0, 2.0, 4.0]])
    with torch.no_grad():
        outputs = model(video, pose, horizon)
    assert outputs["logits"].shape == (1, 4, 7)
    assert outputs["future_pose2d"].shape == (1, 4, 6, 133, 2)


def test_action_loss_does_not_redefine_the_supervised_motion_forecast() -> None:
    model = small_model().train()
    video, pose, horizon = past_inputs(model)
    outputs = model(video, pose, horizon)
    height, width = outputs["object_grid_size"].tolist()
    mask = torch.zeros(2, model.config.scout_frames, height, width)
    mask[..., 1, 1] = 1
    losses = SkeletonFutureLoss(grounding_weight=0.2, transition_weight=0)(
        outputs,
        torch.tensor([1, 4]),
        interaction_object_mask=mask,
    )
    losses["loss"].backward()

    assert torch.isfinite(losses["loss"])
    assert losses["semantic"] > 0
    assert losses["future_branch"] > 0
    assert losses["grounding"] > 0
    assert model.skeleton_encoder.joint_projection[0].weight.grad is not None
    assert all(parameter.grad is None for parameter in model.future_transition.parameters())
    assert model.motion_semantic_residual[-1].weight.grad is not None
    assert model.route_reliability_gate[1].weight.grad is not None
    assert model.future_predictor.output_projection[1].weight.grad is not None
    assert model.object_router.query_projection.weight.grad is not None
    assert model.local_video_encoder.backbone[0].weight.grad is not None
    assert all(parameter.grad is None for parameter in model.scene_encoder.parameters())


def test_full_motion_residual_starts_safe_but_can_change_action_logits() -> None:
    model = small_model().eval()
    video, pose, horizon = past_inputs(model, batch=1)
    with torch.no_grad():
        initial = model(video, pose, horizon)
    assert torch.allclose(initial["dynamic_route_gate"], torch.full((1,), 0.05))
    assert torch.allclose(initial["dynamic_semantic_gate"], torch.full((1,), 0.25))
    assert torch.equal(
        initial["dynamic_semantic_residual_norm"],
        torch.zeros_like(initial["dynamic_semantic_residual_norm"]),
    )

    with torch.no_grad():
        model.motion_semantic_residual[-1].bias.fill_(0.1)
        changed = model(video, pose, horizon)
    assert not torch.equal(changed["logits"], initial["logits"])
    assert (changed["dynamic_semantic_residual_norm"] > 0).all()

    model.set_dynamic_routing_alpha(0.0)
    with torch.no_grad():
        disabled = model(video, pose, horizon)
        model.motion_semantic_residual[-1].bias.zero_()
        disabled_without_residual = model(video, pose, horizon)
    assert torch.equal(disabled["logits"], disabled_without_residual["logits"])
    assert not disabled["dynamic_semantic_effect_norm"].any()


def test_full_learned_gates_support_bfloat16_autocast() -> None:
    # Exercise the training autocast path used by the formal CUDA run.  CPU
    # TransformerEncoder's eval-only fused path requires matching FP32 weights.
    model = small_model().train()
    video, pose, horizon = past_inputs(model, batch=1)
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        outputs = model(video, pose, horizon)
    assert torch.isfinite(outputs["logits"]).all()
    assert torch.isfinite(outputs["dynamic_route_gate"]).all()


def test_training_only_future_teacher_is_a_loss_target_not_a_model_input() -> None:
    parameters = set(inspect.signature(SkeletonFutureLoss.forward).parameters)
    assert {"future_pose2d_target", "future_pose2d_valid"} <= parameters
    assert "future_pose2d" not in inspect.signature(SkeletonFutureAnticipator.forward).parameters


def test_trajectory_loss_directly_trains_zero_initialized_pose_head() -> None:
    model = small_model().train()
    model.set_dynamic_routing_alpha(0.0)
    video, pose, horizon = past_inputs(model, batch=1)
    outputs = model(video, pose, horizon)
    target = outputs["future_pose2d_raw"].detach().clone()
    target[:, :, 0, 0] += 0.1
    valid = torch.zeros(target.shape[:-1], dtype=torch.bool)
    valid[:, :, 0] = True
    losses = SkeletonFutureLoss(
        skeleton_weight=0,
        semantic_multiscale_weight=0,
        future_branch_weight=0,
        smoothness_weight=0,
        trajectory_weight=1,
        trajectory_scale=1,
        transition_weight=0,
    )(
        outputs,
        torch.tensor([1]),
        future_pose2d_target=target,
        future_pose2d_valid=valid,
    )
    losses["loss"].backward()
    gradient = model.future_transition.pose_head[1].weight.grad
    assert losses["trajectory_raw"] > 0
    assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_two_step_gradient_contract_keeps_alpha_zero_route_static() -> None:
    model = small_model().train()
    video, pose, _horizon = past_inputs(model, batch=1)
    video = video[:, None].expand(-1, 4, -1, -1, -1, -1).contiguous()
    pose = pose[:, None].expand(-1, 4, -1, -1, -1).contiguous()
    horizon = torch.tensor([[0.5, 1.0, 2.0, 4.0]])
    with torch.no_grad():
        target = model(video, pose, horizon)["future_pose2d_raw"].clone()
    target[..., 0, 0] += 0.1
    target[..., 1:, 9, 0] += 1.0
    valid = torch.zeros(target.shape[:-1], dtype=torch.bool)
    valid[..., (0, 5, 6, 9, 11, 12)] = True
    criterion = SkeletonFutureLoss(
        skeleton_weight=0,
        semantic_multiscale_weight=0,
        future_branch_weight=0,
        smoothness_weight=0,
        trajectory_weight=1,
        trajectory_scale=1,
        transition_weight=1,
    )
    report = run_gradient_contract(
        model,
        criterion,
        {
            "exo_video": video,
            "tracked_pose": pose,
            "horizon": horizon,
            "target": torch.tensor([1]),
            "future_pose2d_target": target,
            "future_pose2d_valid": valid,
        },
        torch.device("cpu"),
        torch.optim.AdamW(model.parameters(), lr=1e-3),
    )

    assert report["trajectory_effective_count"] > 0
    assert report["transition_effective_count"] > 0
    assert report["pose_head_grad_l1_step1"] > 0
    assert report["part_head_grad_l1_step1"] > 0
    assert report["future_decoder_grad_l1_step2"] > 0
    assert report["initial_raw_offset_l1"] == 0
    assert report["raw_offset_l1_after_step1"] > 0
    assert report["dynamic_routing_alpha"] == 0


def test_gradient_smoke_accepts_only_fresh_or_static_transfer_initialization() -> None:
    assert (
        _validate_smoke_initialization(SimpleNamespace(transfer_static_to_full=False, resume=None))
        == "from_scratch"
    )
    with pytest.raises(ValueError, match="cannot use --resume"):
        _validate_smoke_initialization(
            SimpleNamespace(transfer_static_to_full=False, resume="latest.pt")
        )


def test_gradient_smoke_accepts_any_completed_static_epoch(tmp_path) -> None:
    checkpoint = tmp_path / "epoch_004.pt"
    torch.save(
        {
            "epoch": 3,
            "progress": None,
            "arguments": {"experiment_variant": "static-routing"},
        },
        checkpoint,
    )
    _validate_completed_static_checkpoint(checkpoint)

    torch.save(
        {
            "epoch": 3,
            "progress": {"partial_epoch": 3},
            "arguments": {"experiment_variant": "static-routing"},
        },
        checkpoint,
    )
    with pytest.raises(ValueError, match="completed static-routing checkpoint"):
        _validate_completed_static_checkpoint(checkpoint)


def _future_motion_teacher(steps: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    target = torch.zeros(1, steps, 133, 2)
    target[:, :, 5] = torch.tensor((-0.2, 0.0))
    target[:, :, 6] = torch.tensor((0.2, 0.0))
    target[:, :, 11] = torch.tensor((-0.15, 0.4))
    target[:, :, 12] = torch.tensor((0.15, 0.4))
    target[:, :, 9] = torch.tensor((-0.4, 0.0))
    valid = torch.zeros(1, steps, 133, dtype=torch.bool)
    valid[:, :, (5, 6, 9, 11, 12)] = True
    return target, valid


def test_future_transition_targets_separate_part_and_root_motion() -> None:
    wrist_target, valid = _future_motion_teacher()
    wrist_target[:, 2:, 9, 0] += 0.1
    hazard, decision, event = future_transition_hazard_targets(wrist_target, valid)
    assert hazard.shape == decision.shape == (1, 5, 11)
    assert event.shape == (1, 11)
    assert hazard[0, 2, 3]
    assert torch.equal(decision[0, :, 3], torch.tensor([False, True, True, False, False]))
    assert not hazard[0, :, 10].any()

    translated, valid = _future_motion_teacher()
    translated[:, 2:, valid[0, 0], 0] += 0.1
    hazard, _decision, _event = future_transition_hazard_targets(translated, valid)
    assert hazard[0, 2, 10]
    assert not hazard[0, :, :10].any()


def test_future_transition_targets_require_persistence_and_right_censor_gaps() -> None:
    target, valid = _future_motion_teacher()
    target[:, 2, 9, 0] += 0.1
    hazard, decision, _event = future_transition_hazard_targets(target, valid)
    assert not hazard.any()
    assert decision[0, 4, 3]

    target[:, 3:, 9, 0] += 0.1
    valid[:, 2, 9] = False
    hazard, decision, _event = future_transition_hazard_targets(target, valid)
    assert not hazard[0, :, 3].any()
    assert torch.equal(decision[0, :, 3], torch.tensor([False, True, False, False, False]))


def test_future_transition_targets_ignore_changing_joint_visibility() -> None:
    target, valid = _future_motion_teacher()
    target[:, :, 91] = torch.tensor((-0.45, 0.0))
    valid[:, :2, 91] = True
    hazard, _decision, _event = future_transition_hazard_targets(target, valid)
    assert not hazard[0, :, 3].any()


def test_transition_statistics_are_part_balanced_censored_bce() -> None:
    target, valid = _future_motion_teacher()
    target[:, 2:, 9, 0] += 0.1
    logits = torch.zeros(1, 5, 11, requires_grad=True)
    value_sum, count, events, censored, decisions = part_balanced_transition_statistics(
        logits, target, valid
    )
    assert torch.allclose(value_sum / count, logits.new_tensor(2.0).log())
    assert count == events + censored
    assert events == 1
    assert decisions > count
    value_sum.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_transition_loss_is_ce_scaled_and_reports_censor_metrics() -> None:
    target, valid = _future_motion_teacher()
    target[:, 2:, 9, 0] += 0.1
    hazard_logits = torch.zeros(1, 5, 11, requires_grad=True)
    losses = SkeletonFutureLoss(
        semantic_weight=0,
        semantic_multiscale_weight=0,
        skeleton_weight=0,
        future_branch_weight=0,
        smoothness_weight=0,
        transition_weight=1,
    )(
        {"logits": torch.zeros(1, 7), "future_hazard_logits": hazard_logits},
        torch.tensor([0]),
        future_pose2d_target=target,
        future_pose2d_valid=valid,
    )
    assert torch.allclose(losses["transition"], hazard_logits.new_tensor(7.0).log())
    assert losses["transition_raw_count"] == 3
    assert losses["transition_event_count"] == 1
    assert losses["transition_censored_count"] == 2
    losses["loss"].backward()
    assert hazard_logits.grad is not None and hazard_logits.grad.abs().sum() > 0


def test_trajectory_statistics_ignore_face_and_balance_anatomical_parts() -> None:
    prediction = torch.zeros(1, 2, 133, 2, requires_grad=True)
    target = torch.ones_like(prediction)
    face_only = torch.zeros(1, 2, 133, dtype=torch.bool)
    face_only[:, :, WHOLEBODY133_FACE] = True
    value_sum, count = part_balanced_trajectory_statistics(prediction, target, face_only, beta=0.05)
    assert count == 0
    assert value_sum == 0

    routing = face_only.clone().fill_(False)
    routing[:, :, 0] = True
    routing[:, :, 9] = True
    value_sum, count = part_balanced_trajectory_statistics(prediction, target, routing, beta=0.05)
    assert count == 4  # two supported parts across two teacher steps
    assert value_sum > 0


def test_constant_velocity_routes_have_zero_smoothness() -> None:
    time = torch.arange(4, dtype=torch.float32)
    route = torch.stack((time, 2 * time), dim=-1)[None]
    value_sum, count = canonical_curve_statistics(route)
    assert count > 0
    assert value_sum < 1e-10


def test_missing_route_gap_does_not_bridge_unbounded_frames() -> None:
    values = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [3.0, 0.0]]])
    valid = torch.tensor([[True, True, False, True]])
    value_sum, count = canonical_curve_statistics(values, valid, max_gap_frames=0)
    assert value_sum < 1e-12
    assert count > 0


def test_invalid_prototypes_are_rejected() -> None:
    model = small_model()
    with pytest.raises(ValueError, match="zero vectors"):
        SkeletonFutureAnticipator(
            model.config,
            scene_encoder=DINOv2Encoder(FakeDINOv2(), patch_size=8),
            local_video_encoder=X3DFeatureEncoder(fake_x3d(), output_dim=24),
            class_text_embeddings=torch.zeros(model.config.num_classes, model.config.semantic_dim),
        )
