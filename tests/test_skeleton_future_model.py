import pytest
import torch
from torch import nn

from skeleton_future_anticipation import (
    DINOv2Encoder,
    GlobalContextBaseline,
    ObjectRouter,
    SkeletonFutureAnticipator,
    SkeletonFutureConfig,
    SkeletonFutureLoss,
    TemporalSlice,
    TubeCropper,
    X3DFeatureEncoder,
    coco17_parts,
    future_3d_onset_target,
)
from skeleton_future_anticipation.parts import part_membership_matrix


class FakeDINOv2(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_projection = nn.Conv2d(3, 32, kernel_size=8, stride=8)
        self.batch_sizes: list[int] = []

    def forward_features(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        self.batch_sizes.append(images.shape[0])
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


def small_model() -> SkeletonFutureAnticipator:
    config = SkeletonFutureConfig(
        num_classes=7,
        fps=4,
        skeleton_dim=32,
        visual_dim=32,
        video_dim=24,
        num_heads=4,
        skeleton_layers=1,
        future_layers=1,
        future_transition_steps=6,
        scout_frames=2,
        tube_frames=4,
        crop_size=16,
        dropout=0.0,
        slices=(
            TemporalSlice(4, 2),
            TemporalSlice(8, 2),
            TemporalSlice(12, 3),
        ),
    )
    return SkeletonFutureAnticipator(
        config,
        scene_encoder=DINOv2Encoder(FakeDINOv2(), patch_size=8),
        tube_encoder=X3DFeatureEncoder(fake_x3d(), output_dim=24),
    )


def test_global_context_baselines_remove_future_routing() -> None:
    model = small_model()
    config = model.config
    exo = torch.rand(2, 12, 3, 24, 32)
    pose = torch.rand(2, 12, 17, 3)
    pose[..., :2] = pose[..., :2] * 2 - 1
    horizon = torch.tensor([0.5, 1.0])

    rgb = GlobalContextBaseline(
        config,
        tube_encoder=X3DFeatureEncoder(fake_x3d(), output_dim=24),
        use_skeleton=False,
    )
    fusion = GlobalContextBaseline(
        config,
        tube_encoder=X3DFeatureEncoder(fake_x3d(), output_dim=24),
        use_skeleton=True,
    )

    assert rgb(exo, horizon)["logits"].shape == (2, config.num_classes)
    outputs = fusion(exo, horizon, pose)
    assert outputs["logits"].shape == (2, config.num_classes)
    assert outputs["skeleton_logits"].shape == (2, config.num_classes)
    assert not hasattr(fusion, "future_transition")
    assert not hasattr(fusion, "object_router")


def loss_without_pose_teacher(**kwargs: float) -> SkeletonFutureLoss:
    options = {
        "transition_weight": 0.0,
        "order_weight": 0.0,
        "hierarchy_weight": 0.0,
    }
    options.update(kwargs)
    return SkeletonFutureLoss(**options)


@pytest.mark.parametrize(
    "kwargs",
    (
        {"num_classes": 0},
        {"num_joints": 10},
        {"fps": 0},
        {"skeleton_dim": 0},
        {"skeleton_dim": 33, "num_heads": 3},
        {"num_heads": 0},
        {"skeleton_layers": 0},
        {"future_layers": 0},
        {"mlp_ratio": 0},
        {"crop_size": 0},
        {"tube_frames": 1},
        {"dropout": 1.0},
        {"transition_prior_weight": float("nan")},
        {"min_pose_confidence": float("nan")},
        {"crop_fraction": float("nan")},
        {"slices": ()},
    ),
)
def test_config_rejects_invalid_model_contracts(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SkeletonFutureConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    (
        {"transition_weight": -1.0},
        {"view_weight": float("nan")},
        {"teacher_fps": 0.0},
        {"onset_threshold_z": 0.0},
        {"onset_min_speed": -1.0},
        {"onset_min_duration": 0.0},
        {"max_root_gap_seconds": -1.0},
    ),
)
def test_loss_rejects_invalid_training_contracts(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SkeletonFutureLoss(**kwargs)


def test_public_visual_modules_reject_invalid_shapes_and_sizes() -> None:
    with pytest.raises(ValueError, match="patch_size"):
        DINOv2Encoder(FakeDINOv2(), patch_size=0)
    with pytest.raises(ValueError, match="output_dim"):
        X3DFeatureEncoder(fake_x3d(), output_dim=0)
    with pytest.raises(ValueError, match="crop_size"):
        TubeCropper(crop_size=0, crop_fraction=0.5)

    router = ObjectRouter(visual_dim=2)
    with pytest.raises(ValueError, match="future_view"):
        router(torch.ones(1, 1, 2), torch.ones(1, 1, 1, 2), (1, 1))
    with pytest.raises(ValueError, match="positive"):
        router(torch.ones(1, 2), torch.ones(1, 1, 1, 2), (0, 1))


def past_inputs(model: SkeletonFutureAnticipator, batch: int = 2) -> tuple[torch.Tensor, ...]:
    pose = torch.empty(batch, model.config.observation_frames, 17, 3)
    pose[..., :2].uniform_(-0.8, 0.8)
    pose[..., 2].uniform_(0.5, 1.0)
    horizons = torch.linspace(0.5, 2.0, batch)
    return (
        torch.rand(batch, 8, 3, 32, 32),
        pose,
        horizons,
        torch.rand(batch, 3, 3, 32, 32),
    )


def future_pose(batch: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    pose = torch.zeros(batch, 46, 17, 3)
    pose[:, :, 5, 0] = -0.5
    pose[:, :, 6, 0] = 0.5
    pose[:, :, 11, 0] = -0.3
    pose[:, :, 12, 0] = 0.3
    for frame in range(17, 46):
        pose[:, frame, 10, 0] = 0.03 * (frame - 16)
    for frame in range(23, 46):
        pose[:, frame, 8, 1] = 0.03 * (frame - 22)
    for frame in range(29, 46):
        pose[:, frame, :5, 2] = 0.03 * (frame - 28)
    return pose, torch.ones(batch, 46, 17, dtype=torch.bool)


class FixedTransition(nn.Module):
    def __init__(self, steps: int, parts: int, *, reverse: bool) -> None:
        super().__init__()
        onset_probabilities = torch.zeros(steps, parts)
        order = torch.arange(parts - 1, -1, -1) if reverse else torch.arange(parts)
        onset_probabilities[order % steps, torch.arange(parts)] = 0.8
        self.register_buffer("onset_probabilities", onset_probabilities)

    def forward(
        self,
        skeleton_tokens: torch.Tensor,
        intention: torch.Tensor,
        horizon: torch.Tensor,
        token_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        del skeleton_tokens, horizon, token_valid
        onset = self.onset_probabilities[None].expand(intention.shape[0], -1, -1)
        activity = onset.sum(dim=1)
        conditional = onset / activity[:, None].clamp_min(1e-6)
        phases = torch.linspace(
            0,
            1,
            onset.shape[1],
            device=onset.device,
            dtype=onset.dtype,
        )
        return {
            "hazard_logits": torch.zeros_like(onset),
            "onset_probabilities": onset,
            "part_activity": activity,
            "expected_phase": torch.einsum("btp,t->bp", conditional, phases),
        }


def test_future_3d_teacher_recovers_first_part_onsets() -> None:
    pose, valid = future_pose(batch=1)
    membership = part_membership_matrix(coco17_parts(), 17)
    onset, observed, time_valid, supervised = future_3d_onset_target(
        pose,
        valid,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
    )
    assert time_valid.any()
    assert time_valid[0, :-1, 5].all() and not time_valid[0, -1, 5]
    assert supervised[0, [0, 4, 5]].all()
    assert observed[0, [0, 4, 5]].all()
    head, right_elbow, right_wrist = onset[0, 0], onset[0, 4], onset[0, 5]
    assert right_wrist < right_elbow < head

    pose[:, 38:, 10, 0] += 5
    later_peak_onset = future_3d_onset_target(
        pose,
        valid,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
    )[0]
    assert later_peak_onset[0, 5] == right_wrist


def test_future_3d_teacher_finds_pre_action_onset_after_baseline() -> None:
    pose = torch.zeros(1, 46, 17, 3)
    pose[:, :, 5, 0], pose[:, :, 6, 0] = -0.5, 0.5
    pose[:, :, 11, 0], pose[:, :, 12, 0] = -0.3, 0.3
    for frame in range(10, 46):
        pose[:, frame, 10, 0] = 0.03 * (frame - 9)
    membership = part_membership_matrix(coco17_parts(), 17)
    onset, observed, _, _ = future_3d_onset_target(
        pose,
        None,
        membership,
        num_steps=46,
        search_start_index=torch.tensor([8.0]),
    )
    assert observed[0, 5]
    action_boundary_bin = round((15 - 8) * 45 / (45 - 8))
    assert 1 <= onset[0, 5] <= 2  # symmetric 3-frame smoothing may shift one frame
    assert onset[0, 5] < action_boundary_bin


def test_future_3d_teacher_rejects_static_noise_and_detects_root_motion() -> None:
    membership = part_membership_matrix(coco17_parts(), 17)
    base = torch.zeros(32, 46, 17, 3)
    base[..., 0] = torch.linspace(-0.5, 0.5, 17)
    base[:, :, 5, 0], base[:, :, 6, 0] = -0.25, 0.25
    base[:, :, 11, 0], base[:, :, 12, 0] = -0.2, 0.2
    torch.manual_seed(3)
    noisy = base + 0.001 * torch.randn_like(base)
    _, noisy_events, _, supervised = future_3d_onset_target(
        noisy,
        None,
        membership,
        num_steps=15,
        search_start_index=torch.full((32,), 15.0),
    )
    false_event_rate = (noisy_events & supervised).sum() / supervised.sum()
    assert false_event_rate < 0.05

    translated = base[:1].clone()
    for frame in range(17, translated.shape[1]):
        translated[:, frame:, :, 0] += 0.02
    _, events, _, _ = future_3d_onset_target(
        translated,
        None,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
    )
    assert not events[0, :-1].any()
    assert events[0, -1]


def test_future_3d_teacher_detects_direction_change_not_constant_motion() -> None:
    membership = part_membership_matrix(coco17_parts(), 17)
    continuing = torch.zeros(1, 46, 17, 3)
    continuing[:, :, 5, 0], continuing[:, :, 6, 0] = -0.5, 0.5
    continuing[:, :, 11, 0], continuing[:, :, 12, 0] = -0.3, 0.3
    for frame in range(46):
        continuing[:, frame, 10, 0] = 0.03 * frame
    reversing = continuing.clone()
    for frame in range(18, 46):
        reversing[:, frame, 10, 0] = 0.03 * 18 - 0.03 * (frame - 18)

    _, continuing_events, _, continuing_supervised = future_3d_onset_target(
        continuing,
        None,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
    )
    _, reversing_events, _, reversing_supervised = future_3d_onset_target(
        reversing,
        None,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
    )
    right_wrist = 5
    assert continuing_supervised[0, right_wrist]
    assert reversing_supervised[0, right_wrist]
    assert not continuing_events[0, right_wrist]
    assert reversing_events[0, right_wrist]


def test_future_3d_teacher_detects_internal_head_rotation() -> None:
    pose = torch.zeros(1, 46, 17, 3)
    pose[:, :, 5, 0], pose[:, :, 6, 0] = -0.5, 0.5
    pose[:, :, 11, 0], pose[:, :, 12, 0] = -0.3, 0.3
    head = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [-0.2, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.0, -0.2, 0.0],
            [0.0, 0.2, 0.0],
        ]
    )
    pose[:, :, :5] = head
    constant_rotation = pose.clone()
    for frame in range(pose.shape[1]):
        angle = torch.tensor(0.12 * frame)
        rotation = torch.tensor(
            [
                [angle.cos(), -angle.sin(), 0.0],
                [angle.sin(), angle.cos(), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        constant_rotation[:, frame, :5] = head @ rotation.T
    for frame in range(18, pose.shape[1]):
        angle = torch.tensor(0.12 * (frame - 17))
        rotation = torch.tensor(
            [
                [angle.cos(), -angle.sin(), 0.0],
                [angle.sin(), angle.cos(), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        pose[:, frame, :5] = head @ rotation.T

    membership = part_membership_matrix(coco17_parts(), 17)
    _, events, _, supervised = future_3d_onset_target(
        pose,
        None,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
    )
    assert supervised[0, 0]
    assert events[0, 0]
    _, constant_events, _, _ = future_3d_onset_target(
        constant_rotation,
        None,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
    )
    assert not constant_events[0, 0]


def test_future_3d_teacher_censors_when_fixed_part_joints_disappear() -> None:
    pose = torch.zeros(1, 46, 17, 3)
    pose[:, :, 5, 0], pose[:, :, 6, 0] = -0.5, 0.5
    pose[:, :, 11, 0], pose[:, :, 12, 0] = -0.3, 0.3
    head = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [-0.2, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.0, -0.2, 0.0],
            [0.0, 0.2, 0.0],
        ]
    )
    for frame in range(pose.shape[1]):
        angle = torch.tensor(0.12 * frame)
        rotation = torch.tensor(
            [
                [angle.cos(), -angle.sin(), 0.0],
                [angle.sin(), angle.cos(), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        pose[:, frame, :5] = head @ rotation.T
    valid = torch.ones(1, 46, 17, dtype=torch.bool)
    valid[:, 18:, 3:5] = False

    membership = part_membership_matrix(coco17_parts(), 17)
    _, events, time_valid, supervised = future_3d_onset_target(
        pose,
        valid,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
    )
    assert supervised[0, 0]
    assert not events[0, 0]
    assert time_valid[0, :, 0].any() and not time_valid[0, -1, 0]


def test_future_3d_teacher_excludes_unconfirmable_tail_onsets() -> None:
    pose = torch.zeros(1, 46, 17, 3)
    pose[:, :, 5, 0], pose[:, :, 6, 0] = -0.5, 0.5
    pose[:, :, 11, 0], pose[:, :, 12, 0] = -0.3, 0.3
    pose[:, -1, 10, 0] = 1.0
    membership = part_membership_matrix(coco17_parts(), 17)
    _, events, time_valid, supervised = future_3d_onset_target(
        pose,
        None,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
    )
    right_wrist = 5
    assert supervised[0, right_wrist]
    assert not events[0, right_wrist]
    assert not time_valid[0, -1, right_wrist]


def test_future_3d_teacher_rejects_too_short_search_prefix() -> None:
    pose = torch.zeros(1, 46, 17, 3)
    pose[:, :, 5, 0], pose[:, :, 6, 0] = -0.5, 0.5
    pose[:, :, 11, 0], pose[:, :, 12, 0] = -0.3, 0.3
    valid = torch.ones(1, 46, 17, dtype=torch.bool)
    valid[:, 16:, 10] = False
    membership = part_membership_matrix(coco17_parts(), 17)
    _, events, time_valid, supervised = future_3d_onset_target(
        pose,
        valid,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
    )
    right_wrist = 5
    assert not supervised[0, right_wrist]
    assert not events[0, right_wrist]
    assert not time_valid[0, :, right_wrist].any()


def test_future_3d_teacher_detects_signed_internal_deformation_change() -> None:
    membership = part_membership_matrix(coco17_parts(), 17)

    def deform(reverse: bool) -> torch.Tensor:
        pose = torch.zeros(1, 46, 17, 3)
        pose[:, :, 5, 0], pose[:, :, 6, 0] = -0.5, 0.5
        pose[:, :, 11, 0], pose[:, :, 12, 0] = -0.3, 0.3
        for frame in range(pose.shape[1]):
            distance = 0.01 * frame
            if reverse and frame >= 18:
                distance = 0.01 * 18 - 0.01 * (frame - 18)
            pose[:, frame, 1, 0] = -0.2 - distance
            pose[:, frame, 2, 0] = 0.2 + distance
            pose[:, frame, 3, 1], pose[:, frame, 4, 1] = -0.2, 0.2
        return pose

    _, constant_events, _, _ = future_3d_onset_target(
        deform(False),
        None,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
    )
    _, reversing_events, _, supervised = future_3d_onset_target(
        deform(True),
        None,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
    )
    assert supervised[0, 0]
    assert not constant_events[0, 0]
    assert reversing_events[0, 0]


def test_transition_order_changes_routing_and_action_logits() -> None:
    torch.manual_seed(7)
    model = small_model().eval()
    exo, pose2d, horizon, _ = past_inputs(model)
    parts = model.skeleton_encoder.num_parts + 1
    model.future_transition = FixedTransition(
        model.config.future_transition_steps, parts, reverse=False
    )
    with torch.no_grad():
        forward_order = model(exo, pose2d, horizon)
    model.future_transition = FixedTransition(
        model.config.future_transition_steps, parts, reverse=True
    )
    with torch.no_grad():
        reverse_order = model(exo, pose2d, horizon)

    assert torch.allclose(
        forward_order["future_part_activity"], reverse_order["future_part_activity"]
    )
    assert not torch.allclose(
        forward_order["expected_transition_phase"],
        reverse_order["expected_transition_phase"],
    )
    assert not torch.allclose(
        forward_order["frame_part_weights"], reverse_order["frame_part_weights"]
    )
    assert not torch.allclose(forward_order["logits"], reverse_order["logits"])


def test_transition_signal_cannot_bypass_routed_tube_features() -> None:
    class ConstantTube(nn.Module):
        def forward(self, tubes: torch.Tensor) -> torch.Tensor:
            return tubes.new_zeros(tubes.shape[0], 24)

    class ConstantView(nn.Module):
        def __init__(self, value: float, dim: int) -> None:
            super().__init__()
            self.value = value
            self.dim = dim

        def forward(
            self,
            skeleton_tokens: torch.Tensor,
            intention: torch.Tensor,
            scene_tokens: torch.Tensor,
            scene_times: torch.Tensor,
            horizon: torch.Tensor,
            token_valid: torch.Tensor,
        ) -> torch.Tensor:
            del skeleton_tokens, scene_tokens, scene_times, horizon, token_valid
            return intention.new_full((intention.shape[0], self.dim), self.value)

    torch.manual_seed(8)
    model = small_model().eval()
    model.tube_encoder = ConstantTube()
    exo, pose2d, horizon, _ = past_inputs(model, batch=1)
    parts = model.skeleton_encoder.num_parts + 1
    model.future_transition = FixedTransition(
        model.config.future_transition_steps, parts, reverse=False
    )
    with torch.no_grad():
        forward_order = model(exo, pose2d, horizon)
    model.future_transition = FixedTransition(
        model.config.future_transition_steps, parts, reverse=True
    )
    with torch.no_grad():
        reverse_order = model(exo, pose2d, horizon)

    assert not torch.allclose(
        forward_order["frame_part_weights"], reverse_order["frame_part_weights"]
    )
    assert torch.allclose(forward_order["logits"], reverse_order["logits"], atol=1e-6)

    model.future_transition = FixedTransition(
        model.config.future_transition_steps, parts, reverse=False
    )
    model.future_predictor = ConstantView(1.0, model.config.visual_dim)
    with torch.no_grad():
        positive_view = model(exo, pose2d, horizon)
    model.future_predictor = ConstantView(-1.0, model.config.visual_dim)
    with torch.no_grad():
        negative_view = model(exo, pose2d, horizon)
    assert not torch.allclose(
        positive_view["predicted_view"], negative_view["predicted_view"]
    )
    assert torch.allclose(positive_view["logits"], negative_view["logits"], atol=1e-6)


def test_future_view_predictor_uses_scout_frame_order() -> None:
    torch.manual_seed(9)
    model = small_model().eval()
    exo, pose, horizon, _ = past_inputs(model, batch=1)
    with torch.no_grad():
        skeleton = model.skeleton_encoder(pose, horizon)
        scene = model._scene_features(exo[:, [0, -1]])["global"]
        scene_times = torch.tensor([-3.0, 0.0])
        forward = model.future_predictor(
            skeleton["tokens"],
            skeleton["intention"],
            scene,
            scene_times,
            horizon,
            skeleton["token_valid"],
        )
        reverse = model.future_predictor(
            skeleton["tokens"],
            skeleton["intention"],
            scene.flip(1),
            scene_times,
            horizon,
            skeleton["token_valid"],
        )
    assert not torch.allclose(forward, reverse, atol=1e-6)


def test_fixed_pelvis_track_rejects_anchor_switch_motion() -> None:
    model = small_model()
    frames = model.config.observation_frames
    pose2d = torch.zeros(1, frames, 17, 3)
    pose2d[..., 0] = torch.linspace(-0.5, 0.5, 17)
    pose2d[:, :, 5, 1] = pose2d[:, :, 6, 1] = -0.5
    pose2d[:, :, 11, 1] = pose2d[:, :, 12, 1] = 0.3
    pose2d[..., 2] = 1
    missing2d = pose2d.clone()
    missing2d[:, 5:8, 11, 2] = 0
    captured: list[torch.Tensor] = []
    hook = model.skeleton_encoder.root_projection[0].register_forward_pre_hook(
        lambda _module, inputs: captured.append(inputs[0].detach())
    )
    with torch.no_grad():
        model.skeleton_encoder._pose_features(pose2d)
        model.skeleton_encoder._pose_features(missing2d)
    hook.remove()
    assert torch.allclose(captured[0], captured[1], atol=1e-6)

    pose3d = torch.zeros(1, 61, 17, 3)
    pose3d[..., 0] = torch.linspace(-0.5, 0.5, 17)
    pose3d[:, :, 5, 1] = pose3d[:, :, 6, 1] = -0.5
    pose3d[:, :, 11, 1] = pose3d[:, :, 12, 1] = 0.3
    valid3d = torch.ones(1, 61, 17, dtype=torch.bool)
    valid3d[:, 25:28, 11] = False
    membership = part_membership_matrix(coco17_parts(), 17)
    _, events, _, _ = future_3d_onset_target(
        pose3d,
        valid3d,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
    )
    assert not events.any()


def test_reference_uses_better_covered_bilateral_anchor() -> None:
    model = small_model()
    frames = model.config.observation_frames
    pose2d = torch.zeros(1, frames, 17, 3)
    pose2d[..., 0] = torch.linspace(-0.5, 0.5, 17)
    pose2d[:, :, 5, 1] = pose2d[:, :, 6, 1] = -0.5
    pose2d[:, :, 11, 1] = pose2d[:, :, 12, 1] = 0.3
    pose2d[..., 2] = 1
    pose2d[:, 1:, 11:13, 2] = 0
    with torch.no_grad():
        _, _, _, _, root_valid = model.skeleton_encoder._pose_features(pose2d)
    assert root_valid.all()

    pose3d, valid3d = future_pose(batch=1)
    valid3d[:, :, 11:13] = False
    valid3d[:, 0, 11:13] = True
    membership = part_membership_matrix(coco17_parts(), 17)
    _, events, _, supervised = future_3d_onset_target(
        pose3d,
        valid3d,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
    )
    assert supervised[0, 5]
    assert events[0, 5]


def test_reference_center_ignores_confidence_fluctuation() -> None:
    model = small_model()
    frames = model.config.observation_frames
    pose = torch.zeros(1, frames, 17, 3)
    pose[..., 0] = torch.linspace(-0.5, 0.5, 17)
    pose[:, :, 11, 0], pose[:, :, 12, 0] = -0.3, 0.3
    pose[..., 2] = 1
    changed_confidence = pose.clone()
    changed_confidence[:, 3:9, 11, 2] = 0.21
    captured: list[torch.Tensor] = []
    hook = model.skeleton_encoder.root_projection[0].register_forward_pre_hook(
        lambda _module, inputs: captured.append(inputs[0].detach())
    )
    with torch.no_grad():
        model.skeleton_encoder._pose_features(pose)
        model.skeleton_encoder._pose_features(changed_confidence)
    hook.remove()
    assert torch.allclose(captured[0], captured[1], atol=1e-6)


def test_long_root_gap_is_masked_instead_of_interpolated() -> None:
    model = small_model()
    frames = model.config.observation_frames
    pose = torch.zeros(1, frames, 17, 3)
    pose[..., 0] = torch.linspace(-0.5, 0.5, 17)
    pose[..., 2] = 1
    pose[:, 4:9, 11, 2] = 0
    with torch.no_grad():
        _, _, part_valid, _, root_valid = model.skeleton_encoder._pose_features(pose)
    assert root_valid[0, :4].all() and root_valid[0, 9:].all()
    assert not root_valid[0, 4:9].any()
    assert not part_valid[0, 4:9].any()

    pose[..., 0] = torch.linspace(0.2, 0.8, 17)
    exo = torch.rand(1, 8, 3, 32, 32)
    with torch.no_grad():
        outputs = model.eval()(exo, pose, torch.ones(1))
    assert not outputs["body_route_supported"][0, 4:9].any()
    assert torch.all(outputs["body_centers"][0, 4:9] == 0)


def test_long_teacher_root_gap_censors_later_motion() -> None:
    pose = torch.zeros(1, 61, 17, 3)
    pose[:, :, 5, 0], pose[:, :, 6, 0] = -0.5, 0.5
    pose[:, :, 11, 0], pose[:, :, 12, 0] = -0.3, 0.3
    for frame in range(35, 61):
        pose[:, frame, 10, 0] = 0.1 * (frame - 34)
    valid = torch.ones(1, 61, 17, dtype=torch.bool)
    valid[:, 20:30, 11] = False
    membership = part_membership_matrix(coco17_parts(), 17)
    _, events, time_valid, supervised = future_3d_onset_target(
        pose,
        valid,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
        max_root_gap_seconds=0.1,
    )
    right_wrist = 5
    assert supervised[0, right_wrist]
    assert not events[0, right_wrist]
    first_gap = torch.where(~time_valid[0, :, right_wrist])[0][0]
    assert not time_valid[0, first_gap:, right_wrist].any()


def test_single_joint_cannot_supervise_global_root_motion() -> None:
    pose = torch.zeros(1, 61, 17, 3)
    valid = torch.zeros(1, 61, 17, dtype=torch.bool)
    valid[:, :, 0] = True
    pose[:, 17:, 0, 0] = torch.arange(44) * 0.1
    membership = part_membership_matrix(coco17_parts(), 17)
    _, events, _, supervised = future_3d_onset_target(
        pose,
        valid,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
    )
    assert not supervised.any()
    assert not events.any()


def test_sparse_teacher_event_bin_remains_valid() -> None:
    pose = torch.zeros(1, 61, 17, 3)
    pose[:, :, 5, 0], pose[:, :, 6, 0] = -0.5, 0.5
    pose[:, :, 11, 0], pose[:, :, 12, 0] = -0.3, 0.3
    for frame in range(17, 61):
        pose[:, frame, 10, 0] = 0.1 * (frame - 16)
    valid = torch.ones(1, 61, 17, dtype=torch.bool)
    valid[:, 13, 10] = False
    membership = part_membership_matrix(coco17_parts(), 17)
    onset, events, time_valid, _ = future_3d_onset_target(
        pose,
        valid,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
    )
    assert events[0, 5]
    assert time_valid[0, onset[0, 5], 5]


def test_empty_quantization_bins_do_not_censor_low_rate_teacher() -> None:
    pose = torch.zeros(1, 20, 17, 3)
    pose[:, :, 5, 0], pose[:, :, 6, 0] = -0.5, 0.5
    pose[:, :, 11, 0], pose[:, :, 12, 0] = -0.3, 0.3
    for frame in range(12, 20):
        pose[:, frame, 10, 0] = 0.1 * (frame - 11)
    membership = part_membership_matrix(coco17_parts(), 17)
    onset, events, time_valid, supervised = future_3d_onset_target(
        pose,
        None,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([10.0]),
        fps=10.0,
        min_duration_seconds=0.1,
    )
    right_wrist = 5
    assert supervised[0, right_wrist] and events[0, right_wrist]
    valid_bins = torch.where(time_valid[0, :, right_wrist])[0]
    assert time_valid[0, : valid_bins[-1] + 1, right_wrist].all()
    assert not time_valid[0, valid_bins[-1] + 1 :, right_wrist].any()
    assert time_valid[0, onset[0, right_wrist], right_wrist]


def test_missing_motion_at_search_start_disables_part_supervision() -> None:
    pose, valid = future_pose(batch=1)
    valid[:, 15, 10] = False
    membership = part_membership_matrix(coco17_parts(), 17)
    _, events, time_valid, supervised = future_3d_onset_target(
        pose,
        valid,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
    )
    right_wrist = 5
    assert not supervised[0, right_wrist]
    assert not events[0, right_wrist]
    assert not time_valid[0, :, right_wrist].any()


def test_missing_3d_teacher_sample_is_masked_without_breaking_batch() -> None:
    pose, valid = future_pose(batch=2)
    valid[1] = False
    membership = part_membership_matrix(coco17_parts(), 17)
    _, events, time_valid, supervised = future_3d_onset_target(
        pose,
        valid,
        membership,
        num_steps=15,
        search_start_index=torch.full((2,), 15.0),
    )
    assert events[0].any()
    assert not events[1].any()
    assert not time_valid[1].any()
    assert not supervised[1].any()


def test_pose_gap_right_censors_instead_of_resuming_supervision() -> None:
    pose = torch.zeros(1, 61, 17, 3)
    pose[:, :, 5, 0], pose[:, :, 6, 0] = -0.5, 0.5
    pose[:, :, 11, 0], pose[:, :, 12, 0] = -0.3, 0.3
    for frame in range(31, 61):
        pose[:, frame, 10, 0] = 0.1 * (frame - 30)
    valid = torch.ones(1, 61, 17, dtype=torch.bool)
    valid[:, 20:25, 10] = False
    membership = part_membership_matrix(coco17_parts(), 17)
    _, events, time_valid, supervised = future_3d_onset_target(
        pose,
        valid,
        membership,
        num_steps=15,
        search_start_index=torch.tensor([15.0]),
    )
    assert supervised[0, 5]
    assert not events[0, 5]
    first_gap = torch.where(~time_valid[0, :, 5])[0][0]
    assert not time_valid[0, first_gap:, 5].any()


def test_missing_joint_does_not_create_reappearance_motion() -> None:
    model = small_model()
    frames = model.config.observation_frames
    clean = torch.zeros(1, frames, 17, 3)
    clean[..., 0] = torch.linspace(-0.8, 0.8, 17)
    clean[..., 1] = torch.linspace(0.5, -0.5, 17)
    clean[..., 2] = 1
    missing = clean.clone()
    missing[:, 5, 10, :2] = torch.nan
    missing[:, 5, 10, 2] = 0

    with torch.no_grad():
        clean_features = model.skeleton_encoder._pose_features(clean)[0]
        missing_features = model.skeleton_encoder._pose_features(missing)[0]
        clean_tokens = model.skeleton_encoder(clean, torch.ones(1))["tokens"]
        missing_tokens = model.skeleton_encoder(missing, torch.ones(1))["tokens"]
    right_wrist = 5
    assert torch.allclose(
        clean_features[:, 6, right_wrist],
        missing_features[:, 6, right_wrist],
        atol=1e-6,
    )
    assert torch.allclose(clean_tokens, missing_tokens, atol=1e-6)
    assert torch.isfinite(missing_features).all()


def test_fully_missing_slice_is_masked_without_reappearance_velocity() -> None:
    model = small_model()
    frames = model.config.observation_frames
    clean = torch.zeros(1, frames, 17, 3)
    clean[..., 0] = torch.linspace(-0.8, 0.8, 17)
    clean[..., 1] = torch.linspace(0.5, -0.5, 17)
    clean[..., 2] = 1
    missing = clean.clone()
    missing[:, -4:-2, 10, 2] = 0
    spec = model.config.slices[0]
    with torch.no_grad():
        clean_parts = model.skeleton_encoder._pose_features(clean)
        missing_parts = model.skeleton_encoder._pose_features(missing)
        clean_slice = model.skeleton_encoder._slice(
            clean_parts[0], clean_parts[2], spec, 0
        )
        missing_slice = model.skeleton_encoder._slice(
            missing_parts[0], missing_parts[2], spec, 0
        )
        encoded = model.skeleton_encoder(missing, torch.ones(1))

    right_wrist = 5
    first_wrist = right_wrist
    second_wrist = model.skeleton_encoder.num_parts + right_wrist
    assert not missing_slice[1][0, first_wrist]
    assert missing_slice[1][0, second_wrist]
    assert torch.allclose(
        clean_slice[0][:, second_wrist], missing_slice[0][:, second_wrist], atol=1e-6
    )
    assert torch.all(encoded["token_attention"][~encoded["token_valid"]] == 0)


def test_missing_body_frame_is_interpolated_before_video_crop() -> None:
    model = small_model().eval()
    exo, pose, horizon, _ = past_inputs(model, batch=1)
    pose[:, 6, :, 2] = 0
    with torch.no_grad():
        outputs = model(exo, pose, horizon)
    assert not outputs["body_route_valid"][0, 6]
    expected = 0.5 * (
        outputs["body_centers"][0, 5] + outputs["body_centers"][0, 7]
    )
    assert torch.allclose(outputs["body_centers"][0, 6], expected, atol=1e-6)


def test_root_token_and_soft_hierarchy_change_skeleton_features() -> None:
    model = small_model()
    frames = model.config.observation_frames
    static = torch.zeros(1, frames, 17, 3)
    static[..., 0] = torch.linspace(-0.5, 0.5, 17)
    static[:, :, 5, 0], static[:, :, 6, 0] = -0.25, 0.25
    static[:, :, 11, 0], static[:, :, 12, 0] = -0.2, 0.2
    static[..., 2] = 1
    moving = static.clone()
    moving[:, frames // 2 :, :, 0] += torch.linspace(
        0, 0.5, frames - frames // 2
    )[None, :, None]

    with torch.no_grad():
        static_features = model.skeleton_encoder._pose_features(static)
        moving_features = model.skeleton_encoder._pose_features(moving)
    assert torch.allclose(static_features[0], moving_features[0], atol=1e-5)
    assert not torch.allclose(static_features[3], moving_features[3])

    right_wrist = 5
    with torch.no_grad():
        model.skeleton_encoder.hierarchy_parent_gate[right_wrist] = 1
        hierarchical = model.skeleton_encoder._pose_features(static)[0]
    assert not torch.allclose(
        static_features[0][:, :, right_wrist], hierarchical[:, :, right_wrist]
    )


def test_route_curvature_does_not_penalize_constant_velocity() -> None:
    time = torch.arange(4, dtype=torch.float32)
    body_centers = torch.stack((time, 2 * time), dim=-1)[None]
    object_centers = torch.stack((0.5 * time, -time), dim=-1)[None]
    outputs = {
        "logits": torch.zeros(1, 3),
        "skeleton_logits": torch.zeros(1, 3),
        "predicted_view": torch.ones(1, 4),
        "teacher_view": torch.ones(1, 4),
        "body_centers": body_centers,
        "body_route_valid": torch.ones(1, 4, dtype=torch.bool),
        "object_centers": object_centers,
        "future_hazard_logits": torch.zeros(1, 3, 11),
    }
    losses = loss_without_pose_teacher(view_weight=0)(outputs, torch.tensor([1]))
    assert torch.allclose(losses["smoothness"], torch.tensor(0.0))


def test_route_curvature_is_sampling_rate_invariant() -> None:
    def quadratic(steps: int) -> torch.Tensor:
        time = torch.linspace(0, 1, steps)
        return torch.stack((time.square(), torch.zeros_like(time)), dim=-1)[None]

    outputs = {
        "logits": torch.zeros(1, 3),
        "skeleton_logits": torch.zeros(1, 3),
        "predicted_view": torch.ones(1, 4),
        "body_centers": quadratic(60),
        "body_route_valid": torch.ones(1, 60, dtype=torch.bool),
        "object_centers": quadratic(4),
        "future_hazard_logits": torch.zeros(1, 3, 11),
    }
    losses = loss_without_pose_teacher(view_weight=0)(outputs, torch.tensor([1]))
    assert torch.allclose(
        losses["smoothness"], torch.tensor(8 / 81), atol=2e-4
    )


def test_model_and_loss_share_fixed_parts() -> None:
    model = small_model()
    criterion = SkeletonFutureLoss()
    assert torch.equal(model.skeleton_encoder.membership, criterion.membership)


def test_loss_rejects_wrong_hazard_part_count() -> None:
    outputs = {
        "logits": torch.zeros(1, 3),
        "skeleton_logits": torch.zeros(1, 3),
        "predicted_view": torch.ones(1, 4),
        "body_centers": torch.zeros(1, 3, 2),
        "body_route_valid": torch.ones(1, 3, dtype=torch.bool),
        "object_centers": torch.zeros(1, 3, 2),
        "future_hazard_logits": torch.zeros(1, 3, 10),
    }
    with pytest.raises(ValueError, match="loss parts"):
        loss_without_pose_teacher(view_weight=0)(outputs, torch.tensor([1]))


def test_training_forward_loss_and_backward() -> None:
    model = small_model().train()
    exo, pose2d, horizon, future_ego = past_inputs(model)
    pose3d, valid3d = future_pose()
    outputs = model(exo, pose2d, horizon, future_ego)

    assert outputs["logits"].shape == (2, 7)
    assert outputs["skeleton_logits"].shape == (2, 7)
    assert outputs["predicted_view"].shape == (2, 32)
    assert outputs["teacher_view"].shape == (2, 32)
    assert outputs["future_onset_probs"].shape == (2, 6, 11)
    assert torch.allclose(
        outputs["future_onset_probs"][:, :, :-1].sum(dim=1),
        outputs["future_part_activity"],
        atol=1e-6,
    )
    assert torch.all(outputs["future_part_activity"] <= 1)
    assert outputs["future_root_activity"].shape == (2,)
    assert outputs["frame_part_weights"].shape == (2, 12, 10)
    assert torch.allclose(
        outputs["frame_part_weights"].sum(dim=-1), torch.ones(2, 12), atol=1e-6
    )
    assert outputs["body_centers"].shape == (2, 12, 2)
    assert outputs["object_centers"].shape == (2, 2, 2)
    assert outputs["object_attention"].shape == (2, 2, 16)
    assert outputs["tube_features"].shape == (2, 2, 24)

    losses = SkeletonFutureLoss()(
        outputs,
        torch.tensor([1, 4]),
        future_pose3d=pose3d,
        future_pose3d_valid=valid3d,
        future_pose3d_search_start_index=torch.full((2,), 15.0),
    )
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    assert losses["transition"] > 0
    assert losses["order"] > 0
    assert losses["hierarchy"] > 0
    assert losses["view_supervised_samples"] == 2
    assert losses["transition_supervised_parts"] > 0
    assert losses["order_supervised_pairs"] > 0
    assert losses["hierarchy_supervised_edges"] > 0
    assert model.skeleton_encoder.joint_projection[0].weight.grad is not None
    assert model.skeleton_encoder.root_projection[0].weight.grad is not None
    assert model.skeleton_encoder.hierarchy_parent_gate.grad is not None
    assert model.future_transition.part_head[1].weight.grad is not None
    assert model.transition_fusion[1].weight.grad is not None
    assert model.future_predictor.output_projection[1].weight.grad is not None
    assert model.object_router.query_projection.weight.grad is not None
    assert model.tube_encoder.backbone[0].weight.grad is not None
    assert model.classifier.weight.grad is not None
    assert all(parameter.grad is None for parameter in model.scene_encoder.parameters())


def test_tube_encoder_receives_fixed_frame_count() -> None:
    model = small_model().eval()
    exo, pose, horizon, _ = past_inputs(model, batch=1)
    captured: list[torch.Size] = []
    hook = model.tube_encoder.register_forward_pre_hook(
        lambda _module, inputs: captured.append(inputs[0].shape)
    )
    with torch.no_grad():
        model(exo, pose, horizon)
    hook.remove()
    assert captured == [torch.Size((2, 3, model.config.tube_frames, 16, 16))]

    with pytest.raises(ValueError, match="tube frames"):
        model(exo[:, : model.config.tube_frames - 1], pose, horizon)


def test_batch_one_view_teacher_has_gradient() -> None:
    model = small_model().train()
    exo, pose2d, horizon, future_ego = past_inputs(model, batch=1)
    pose3d, valid3d = future_pose(batch=1)
    outputs = model(exo, pose2d, horizon, future_ego)
    losses = SkeletonFutureLoss()(
        outputs,
        torch.tensor([1]),
        future_pose3d=pose3d,
        future_pose3d_valid=valid3d,
        future_pose3d_search_start_index=torch.tensor([15.0]),
    )
    losses["loss"].backward()
    assert losses["view"] > 0
    assert model.future_predictor.output_projection[1].weight.grad.norm() > 0


def test_enabled_teacher_losses_reject_silent_teacher_omission() -> None:
    outputs = {
        "logits": torch.zeros(1, 3),
        "skeleton_logits": torch.zeros(1, 3),
        "predicted_view": torch.ones(1, 4),
        "body_centers": torch.zeros(1, 3, 2),
        "body_route_valid": torch.ones(1, 3, dtype=torch.bool),
        "object_centers": torch.zeros(1, 3, 2),
        "future_hazard_logits": torch.zeros(1, 3, 11),
    }
    with pytest.raises(ValueError, match="future_pose3d is required"):
        SkeletonFutureLoss(view_weight=0)(outputs, torch.tensor([1]))
    with pytest.raises(ValueError, match="teacher_view is required"):
        loss_without_pose_teacher()(outputs, torch.tensor([1]))
    with pytest.raises(ValueError, match="metadata requires"):
        loss_without_pose_teacher(view_weight=0)(
            outputs,
            torch.tensor([1]),
            future_pose3d_search_start_index=torch.tensor([1.0]),
        )


def test_future_view_teacher_ignores_padding_and_allows_missing_samples() -> None:
    torch.manual_seed(11)
    model = small_model().eval()
    exo, pose2d, horizon, _ = past_inputs(model, batch=2)
    future = torch.rand(2, 4, 3, 32, 32)
    valid = torch.tensor([[True, True, True, False], [False, False, False, False]])
    changed_padding = future.clone()
    changed_padding[0, 3] = float("nan")

    with torch.no_grad():
        original = model(exo, pose2d, horizon, future, valid)
        changed = model(exo, pose2d, horizon, changed_padding, valid)

    assert torch.allclose(original["teacher_view"][0], changed["teacher_view"][0])
    assert torch.isfinite(changed["teacher_view"]).all()
    assert original["teacher_view_valid"].tolist() == [True, False]
    losses = loss_without_pose_teacher()(original, torch.tensor([1, 2]))
    assert torch.isfinite(losses["loss"])
    assert losses["view_supervised_samples"] == 1
    assert losses["transition_supervised_parts"] == 0

    without_teacher = model(exo, pose2d, horizon)
    no_view_losses = loss_without_pose_teacher(view_weight=0)(
        without_teacher, torch.tensor([1, 2])
    )
    assert no_view_losses["view"] == 0

    invalid_valid_frame = future.clone()
    invalid_valid_frame[0, 0] = float("nan")
    with pytest.raises(ValueError, match="valid future ego"):
        model(exo, pose2d, horizon, invalid_valid_frame, valid)


def test_future_view_teacher_uniformly_samples_only_scout_frame_count() -> None:
    model = small_model().eval()
    exo, pose, horizon, _ = past_inputs(model, batch=2)
    future = torch.rand(2, 10, 3, 32, 32)
    valid = torch.ones(2, 10, dtype=torch.bool)
    backbone = model.scene_encoder.backbone
    with torch.no_grad():
        model(exo, pose, horizon, future, valid)
    assert backbone.batch_sizes[-1] == 2 * model.config.scout_frames


def test_training_only_teacher_cannot_change_student_logits() -> None:
    torch.manual_seed(13)
    model = small_model().eval()
    exo, pose, horizon, future = past_inputs(model, batch=1)
    with torch.no_grad():
        first = model(exo, pose, horizon, future)
        second = model(exo, pose, horizon, 1 - future)
    assert torch.equal(first["logits"], second["logits"])


def test_horizon_changes_the_student_prediction() -> None:
    torch.manual_seed(17)
    model = small_model().eval()
    exo, pose, _, _ = past_inputs(model, batch=1)
    with torch.no_grad():
        near = model(exo, pose, torch.tensor([0.5]))
        far = model(exo, pose, torch.tensor([2.0]))
    assert not torch.allclose(near["logits"], far["logits"])


def test_root_smoothing_reduces_stationary_tracking_jitter() -> None:
    smoothed = small_model().skeleton_encoder
    unsmoothed_config = SkeletonFutureConfig(
        num_classes=7,
        fps=4,
        skeleton_dim=32,
        visual_dim=32,
        video_dim=24,
        num_heads=4,
        skeleton_layers=1,
        future_layers=1,
        scout_frames=2,
        crop_size=16,
        dropout=0.0,
        root_smoothing_frames=1,
        slices=(TemporalSlice(12, 3),),
    )
    unsmoothed = type(smoothed)(unsmoothed_config)
    frames = smoothed.config.observation_frames
    pose = torch.zeros(32, frames, 17, 3)
    pose[..., 0] = torch.linspace(-0.5, 0.5, 17)
    pose[:, :, 5, 0], pose[:, :, 6, 0] = -0.25, 0.25
    pose[:, :, 11, 0], pose[:, :, 12, 0] = -0.2, 0.2
    pose[..., 2] = 1
    torch.manual_seed(3)
    pose[..., :2] += 0.002 * torch.randn_like(pose[..., :2])

    captured: dict[str, torch.Tensor] = {}
    smooth_hook = smoothed.root_projection[0].register_forward_pre_hook(
        lambda _module, inputs: captured.__setitem__("smooth", inputs[0].detach())
    )
    raw_hook = unsmoothed.root_projection[0].register_forward_pre_hook(
        lambda _module, inputs: captured.__setitem__("raw", inputs[0].detach())
    )
    with torch.no_grad():
        smoothed._pose_features(pose)
        unsmoothed._pose_features(pose)
    smooth_hook.remove()
    raw_hook.remove()
    assert captured["smooth"][..., 2:4].abs().mean() < captured["raw"][..., 2:4].abs().mean()


def test_nonfinite_confidence_is_invalid() -> None:
    model = small_model()
    _, pose, horizon, _ = past_inputs(model, batch=1)
    pose[:, 0, :5, 2] = float("inf")
    with torch.no_grad():
        features = model.skeleton_encoder._pose_features(pose)
    assert not features[2][0, 0, 0]

    exo = torch.rand(1, 8, 3, 32, 32)
    with pytest.raises(ValueError, match="batch sizes"):
        model(exo, pose.repeat(2, 1, 1, 1), horizon)
    with pytest.raises(ValueError, match="tracked_pose must have shape"):
        model(exo, torch.tensor(1.0), horizon)
    with torch.no_grad():
        assert model(exo, pose, torch.tensor([0.25]))["logits"].shape == (1, 7)
    with pytest.raises(ValueError, match="positive"):
        model(exo, pose, torch.tensor([0.0]))
    invalid_exo = exo.clone()
    invalid_exo[:, 0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite RGB"):
        model(invalid_exo, pose, horizon)
    pixel_pose = pose.clone()
    pixel_pose[:, 1, 10, :2] = torch.tensor([100.0, 200.0])
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        model(exo, pixel_pose, horizon)


def test_3d_teacher_requires_explicit_timeline_indices() -> None:
    pose3d, valid3d = future_pose(batch=1)
    membership = part_membership_matrix(coco17_parts(), 17)
    with pytest.raises(ValueError, match="required"):
        future_3d_onset_target(
            pose3d,
            valid3d,
            membership,
            num_steps=15,
        )
    with pytest.raises(ValueError, match="finite"):
        future_3d_onset_target(
            pose3d,
            valid3d,
            membership,
            num_steps=15,
            search_start_index=torch.tensor([15.0]),
            fps=float("nan"),
        )
    with pytest.raises(ValueError, match="boolean"):
        future_3d_onset_target(
            pose3d,
            valid3d.float(),
            membership,
            num_steps=15,
            search_start_index=torch.tensor([15.0]),
        )
    with pytest.raises(ValueError, match="COCO-17"):
        future_3d_onset_target(
            pose3d[:, :, :12],
            valid3d[:, :, :12],
            membership[:, :12],
            num_steps=15,
            search_start_index=torch.tensor([15.0]),
        )
    with pytest.raises(ValueError, match="outside"):
        future_3d_onset_target(
            pose3d,
            valid3d,
            membership,
            num_steps=15,
            search_start_index=torch.tensor([pose3d.shape[1] - 1.0]),
        )
    with pytest.raises(ValueError, match="integer frame"):
        future_3d_onset_target(
            pose3d,
            valid3d,
            membership,
            num_steps=15,
            search_start_index=torch.tensor([15.5]),
        )


def test_rejects_all_masked_final_observation_window() -> None:
    model = small_model()
    frames = model.config.observation_frames
    pose = torch.zeros(1, 2 * frames, 17, 3)
    pose[:, :frames, :, 2] = 1
    with pytest.raises(ValueError, match="valid skeleton frame"):
        model.skeleton_encoder(pose, torch.ones(1))


def test_long_pose_is_cropped_to_the_configured_observation_window() -> None:
    model = small_model().eval()
    exo, pose, horizon, _ = past_inputs(model, batch=1)
    older_pose = pose.clone()
    older_pose[..., :2] *= -1
    long_pose = torch.cat((older_pose, pose), dim=1)
    with torch.no_grad():
        baseline = model(exo, pose, horizon)
        outputs = model(exo, long_pose, horizon)
    assert outputs["frame_part_weights"].shape[1] == model.config.observation_frames
    assert torch.allclose(outputs["body_centers"], baseline["body_centers"])
    assert torch.allclose(outputs["logits"], baseline["logits"])


def test_floating_inputs_are_cast_to_model_dtype() -> None:
    model = small_model().eval()
    exo, pose, horizon, future = past_inputs(model, batch=1)
    future_valid = torch.ones(future.shape[:2], dtype=torch.bool)
    with torch.no_grad():
        outputs = model(
            exo.double(),
            pose.double(),
            horizon.double(),
            future.double(),
            future_valid,
        )
    assert outputs["logits"].dtype == model.classifier.weight.dtype
    assert outputs["teacher_view"].dtype == model.classifier.weight.dtype


def test_object_route_is_identical_in_train_and_eval() -> None:
    model = small_model()
    exo, pose2d, horizon, _ = past_inputs(model)
    model.train()
    with torch.no_grad():
        train_outputs = model(exo, pose2d, horizon)
    model.eval()
    with torch.no_grad():
        eval_outputs = model(exo, pose2d, horizon)
    assert "teacher_view" not in eval_outputs
    assert torch.allclose(
        train_outputs["object_centers"], eval_outputs["object_centers"], atol=1e-6
    )
    assert torch.allclose(
        eval_outputs["object_attention"].sum(dim=-1), torch.ones(2, 2)
    )


def test_object_router_stays_near_one_mode_for_bimodal_attention() -> None:
    router = ObjectRouter(visual_dim=2, temperature=0.1)
    with torch.no_grad():
        router.query_projection.weight.copy_(torch.eye(2))
        router.query_projection.bias.zero_()
        router.key_projection.weight.copy_(torch.eye(2))
        router.key_projection.bias.zero_()
    patches = torch.tensor(
        [[[[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.99, 0.01]]]],
        requires_grad=True,
    )
    routed = router(torch.tensor([[1.0, 0.0]]), patches, (1, 5))
    assert torch.allclose(
        routed["attention"][0, 0, [0, 4]], torch.tensor([0.5, 0.5]), atol=1e-3
    )
    assert routed["centers"][0, 0, 0] < -0.7
    routed["centers"][0, 0, 0].backward()
    assert patches.grad[0, 0, 4].abs().sum() > 1e-6


def test_rejects_short_or_fully_missing_pose() -> None:
    model = small_model()
    exo, pose2d, horizon, _ = past_inputs(model)
    try:
        model(exo, pose2d[:, :-1], horizon)
    except ValueError as error:
        assert "pose frames" in str(error)
    else:
        raise AssertionError("Expected a short tracked pose sequence to fail")

    pose2d[..., 2] = 0
    try:
        model(exo, pose2d, horizon)
    except ValueError as error:
        assert "valid skeleton" in str(error)
    else:
        raise AssertionError("Expected a fully missing pose sequence to fail")
