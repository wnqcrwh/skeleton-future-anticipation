from __future__ import annotations

import inspect

import pytest
import torch
from torch import nn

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
from skeleton_future_anticipation.losses import canonical_curve_statistics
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


def test_past_only_loss_backpropagates_through_future_routing() -> None:
    model = small_model().train()
    video, pose, horizon = past_inputs(model)
    outputs = model(video, pose, horizon)
    height, width = outputs["object_grid_size"].tolist()
    mask = torch.zeros(2, model.config.scout_frames, height, width)
    mask[..., 1, 1] = 1
    losses = SkeletonFutureLoss(grounding_weight=0.2)(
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
    assert model.future_transition.pose_head[1].weight.grad is not None
    assert model.future_predictor.output_projection[1].weight.grad is not None
    assert model.object_router.query_projection.weight.grad is not None
    assert model.local_video_encoder.backbone[0].weight.grad is not None
    assert all(parameter.grad is None for parameter in model.scene_encoder.parameters())


def test_loss_signature_contains_no_privileged_supervision() -> None:
    parameters = set(inspect.signature(SkeletonFutureLoss.forward).parameters)
    forbidden = {
        "future_pose3d",
        "future_pose2d",
        "future_ego_video",
        "future_hand_pose2d",
    }
    assert parameters.isdisjoint(forbidden)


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
