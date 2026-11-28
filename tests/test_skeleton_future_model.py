import pytest
import torch
from torch import nn

from skeleton_future_anticipation import (
    DINOv2Encoder,
    ObjectRouter,
    SkeletonFutureAnticipator,
    SkeletonFutureConfig,
    SkeletonFutureLoss,
    TemporalSlice,
    TubeCropper,
    X3DFeatureEncoder,
    coco17_parts,
    freeze_batchnorm_running_stats,
    future_3d_onset_target,
)
from skeleton_future_anticipation.losses import (
    _future_2d_pose_target,
    active_hand_teacher,
    canonical_curve_statistics,
)
from skeleton_future_anticipation.model import _relative_frame_times
from skeleton_future_anticipation.parts import part_membership_matrix
from skeleton_future_anticipation.temporal import scout_frame_indices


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


class AlternateLocalVideoEncoder(nn.Module):
    """Non-X3D test double proving the model only depends on the tensor contract."""

    def __init__(self, output_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(3, output_dim)
        self.last_input_shape: tuple[int, ...] | None = None

    def forward(self, tubes: torch.Tensor) -> torch.Tensor:
        self.last_input_shape = tuple(tubes.shape)
        return self.projection(tubes.mean(dim=(2, 3, 4)))


class RecordingStem(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_shape: tuple[int, ...] | None = None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        self.input_shape = tuple(inputs.shape)
        return inputs


class OfficialStyleX3DHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.dropout = None
        self.proj = nn.Linear(3, 400)
        self.activation = None
        self.output_pool = nn.AdaptiveAvgPool3d(1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.pool(inputs)
        features = features.permute(0, 2, 3, 4, 1)
        features = self.proj(features).permute(0, 4, 1, 2, 3)
        return self.output_pool(features).flatten(1)


class OfficialStyleX3D(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = RecordingStem()
        self.blocks = nn.ModuleList((self.stem, OfficialStyleX3DHead()))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            inputs = block(inputs)
        return inputs


def small_model() -> SkeletonFutureAnticipator:
    config = SkeletonFutureConfig(
        num_classes=7,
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
    return SkeletonFutureAnticipator(
        config,
        scene_encoder=DINOv2Encoder(FakeDINOv2(), patch_size=8),
        local_video_encoder=X3DFeatureEncoder(fake_x3d(), output_dim=24),
        class_text_embeddings=torch.eye(config.num_classes, config.semantic_dim),
    )


def small_hand_model() -> SkeletonFutureAnticipator:
    base = small_model()
    config = SkeletonFutureConfig(
        **{
            **base.config.__dict__,
            "hand_refinement": "rgb-forecast",
        }
    )
    return SkeletonFutureAnticipator(
        config,
        scene_encoder=DINOv2Encoder(FakeDINOv2(), patch_size=8),
        local_video_encoder=X3DFeatureEncoder(fake_x3d(), output_dim=24),
        class_text_embeddings=base.class_text_embeddings,
    )


def slice_time_centers(model: SkeletonFutureAnticipator, scale_index: int) -> torch.Tensor:
    spec = model.config.slices[scale_index]
    parts = model.skeleton_encoder.num_parts
    features = torch.zeros(
        1,
        model.config.observation_frames,
        parts,
        model.config.skeleton_dim,
    )
    valid = torch.ones(1, model.config.observation_frames, parts, dtype=torch.bool)
    return model.skeleton_encoder._slice(features, valid, spec, scale_index)[2].reshape(
        spec.num_slices, parts
    )[:, 0]


def test_short_slice_uses_exact_frame_center_times() -> None:
    assert torch.equal(slice_time_centers(small_model(), 0), torch.tensor([-0.875, -0.375]))


def test_medium_slice_uses_exact_frame_center_times() -> None:
    assert torch.equal(
        slice_time_centers(small_model(), 1),
        torch.tensor([-1.875, -1.375, -0.875, -0.375]),
    )


def test_long_slice_uses_exact_frame_center_times() -> None:
    assert torch.equal(
        slice_time_centers(small_model(), 2),
        torch.tensor([-2.75, -2.0, -1.25, -0.5]),
    )


def test_scene_indices_use_exact_relative_frame_times() -> None:
    indices = scout_frame_indices(num_frames=12, scout_frames=4)
    times = _relative_frame_times(indices.to(dtype=torch.float32), total_frames=12, fps=4)
    assert torch.equal(times, (indices.to(dtype=torch.float32) - 12) / 4)
    assert times[-1].item() == -0.25


def test_forecast_driven_hand_refinement_uses_three_tubes_and_zero_residual() -> None:
    model = small_hand_model().eval()
    exo, pose, horizon, _ = past_inputs(model)
    outputs = model(exo, pose, horizon)
    assert outputs["hand_selection_logits"].shape == (2, 2)
    assert outputs["tube_features"].shape == (2, 3, model.config.video_dim)
    assert torch.equal(outputs["refined_active_wrist_path"], outputs["coarse_selected_wrist_path"])
    assert outputs["hand_gate"].shape == (2, 1)
    assert outputs["hand_semantic_logits"].shape == (2, model.config.num_classes)
    assert ((0 <= outputs["hand_route_support_fraction"]) & (
        outputs["hand_route_support_fraction"] <= 1
    )).all()


def test_active_hand_teacher_is_root_relative_and_scale_invariant() -> None:
    pose = torch.zeros(1, 6, 17, 2)
    pose[..., 11, 0] = -1
    pose[..., 12, 0] = 1
    pose[..., 5, 0] = -0.5
    pose[..., 6, 0] = 0.5
    pose[..., 9, 0] = 0.25
    pose[..., 10, 0] = torch.arange(6)
    valid = torch.ones(1, 6, 17, dtype=torch.bool)
    teacher, teacher_valid = active_hand_teacher(
        pose, valid, torch.tensor([1]), temperature=0.2
    )
    transformed, transformed_valid = active_hand_teacher(
        pose * 3 + 7, valid, torch.tensor([1]), temperature=0.2
    )
    assert teacher_valid.item() and transformed_valid.item()
    assert teacher.argmax(dim=-1).item() == 1
    assert torch.allclose(teacher, transformed, atol=1e-6)


def test_active_hand_teacher_uses_stable_anchor_and_mean_motion_coverage() -> None:
    pose = torch.zeros(1, 5, 17, 2)
    pose[..., 5, 0] = -1
    pose[..., 6, 0] = 1
    pose[..., 11, 0] = -10
    pose[..., 12, 0] = 10
    pose[..., 9, 0] = torch.tensor([0.0, 1.0, 2.0, 0.0, 0.0])
    pose[..., 10, 0] = torch.arange(5)
    valid = torch.ones(1, 5, 17, dtype=torch.bool)
    valid[:, 3:, 9] = False
    valid[:, 1::2, (11, 12)] = False

    teacher, teacher_valid = active_hand_teacher(
        pose, valid, torch.tensor([0]), temperature=0.2
    )

    assert teacher_valid.item()
    assert torch.allclose(teacher, torch.tensor([[0.5, 0.5]]), atol=1e-6)


def test_active_hand_teacher_requires_minimum_pairs_for_both_hands() -> None:
    pose = torch.zeros(1, 5, 17, 2)
    pose[..., 11, 0] = -1
    pose[..., 12, 0] = 1
    valid = torch.ones(1, 5, 17, dtype=torch.bool)
    valid[..., 10] = False
    _, one_hand_valid = active_hand_teacher(
        pose,
        valid,
        torch.tensor([0]),
        temperature=0.2,
        minimum_pairs=2,
    )
    _, both_hands_valid = active_hand_teacher(
        pose,
        torch.ones_like(valid),
        torch.tensor([0]),
        temperature=0.2,
        minimum_pairs=2,
    )
    assert not one_hand_valid.item()
    assert both_hands_valid.item()


@pytest.mark.parametrize("steps", (4, 15, 60))
def test_canonical_smoothness_is_zero_for_constant_velocity_on_any_source_grid(
    steps: int,
) -> None:
    time = torch.linspace(0, 1, steps)
    trajectory = torch.stack((time, 2 * time), dim=-1)[None]
    total, count = canonical_curve_statistics(trajectory)
    assert count == 14
    assert total == pytest.approx(0, abs=1e-10)


def test_canonical_smoothness_fills_bounded_short_gap() -> None:
    time = torch.linspace(0, 1, 15)
    trajectory = torch.stack((time, 2 * time), dim=-1)[None]
    valid = torch.ones(1, 15, dtype=torch.bool)
    valid[:, 7] = False
    trajectory[:, 7] = 0
    total, count = canonical_curve_statistics(trajectory, valid, max_gap_frames=1)
    assert count > 0
    assert total == pytest.approx(0, abs=1e-10)


def test_canonical_smoothness_preserves_long_gap_without_artificial_spike() -> None:
    time = torch.linspace(0, 1, 15)
    trajectory = torch.stack((time, 2 * time), dim=-1)[None]
    valid = torch.ones(1, 15, dtype=torch.bool)
    valid[:, 5:10] = False
    trajectory[:, 5:10] = 0
    total, count = canonical_curve_statistics(trajectory, valid, max_gap_frames=1)
    assert count > 0
    assert total == pytest.approx(0, abs=1e-10)


def test_canonical_quadratic_smoothness_is_comparable_across_source_grids() -> None:
    energies = []
    for steps in (4, 15, 60):
        time = torch.linspace(0, 1, steps)
        trajectory = torch.stack((time.square(), 2 * time.square()), dim=-1)[None]
        total, count = canonical_curve_statistics(trajectory)
        energies.append((total / count).item())
    assert max(energies) == pytest.approx(min(energies), rel=0.15)


def test_hand_route_support_fraction_tracks_zero_partial_and_full_coverage() -> None:
    model = small_hand_model().eval()
    frames = model.config.observation_frames
    pose = torch.zeros(3, frames, 17, 3)
    pose[..., 2] = 0
    for sample, supported in ((1, frames // 2), (2, frames)):
        pose[sample, :supported, (7, 9), :2] = 0.25
        pose[sample, :supported, (7, 9), 2] = 1
    selection = torch.tensor([[1.0, 0.0]]).expand(3, -1)
    _, _, support = model._selected_hand_route(pose, selection, (32, 32))
    assert torch.allclose(support, torch.tensor([0.0, 0.5, 1.0]))


def test_wrist_regression_follows_detached_student_hand_not_teacher_argmax() -> None:
    model = small_hand_model().eval()
    exo, pose, horizon, _ = past_inputs(model)
    outputs = model(exo, pose, horizon)
    teacher_pose = torch.zeros(2, 8, 17, 2)
    teacher_pose[..., 11, 0] = -1
    teacher_pose[..., 12, 0] = 1
    teacher_pose[..., 5, 0] = -0.5
    teacher_pose[..., 6, 0] = 0.5
    teacher_pose[..., 9, 0] = 0.25
    teacher_pose[..., 10, 0] = torch.arange(8)
    teacher_valid = torch.ones(2, 8, 17, dtype=torch.bool)
    search_start = torch.ones(2, dtype=torch.long)
    target, _ = _future_2d_pose_target(
        teacher_pose,
        teacher_valid,
        num_steps=outputs["future_pose2d"].shape[1],
        search_start_index=search_start,
    )
    outputs["hand_selection_st"] = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    outputs["refined_active_wrist_path"] = target[:, :, 9].clone()
    outputs["coarse_selected_wrist_path"] = target[:, :, 9].clone()
    outputs["hand_route_support_fraction"] = torch.ones(2)
    losses = SkeletonFutureLoss(
        grounding_weight=0,
        transition_weight=0,
        view_weight=0,
    )(
        outputs,
        torch.tensor([0, 1]),
        future_pose2d=teacher_pose,
        future_pose2d_valid=teacher_valid,
        future_pose2d_search_start_index=search_start,
    )
    assert losses["hand_wrist"] == pytest.approx(0)


def test_hand_wrist_loss_remains_usable_without_hand_select_teacher() -> None:
    model = small_hand_model().eval()
    exo, pose, horizon, _ = past_inputs(model, batch=1)
    outputs = model(exo, pose, horizon)
    teacher_pose = torch.zeros(1, 8, 17, 2)
    teacher_pose[..., 11, 0] = -1
    teacher_pose[..., 12, 0] = 1
    teacher_valid = torch.ones(1, 8, 17, dtype=torch.bool)
    teacher_valid[..., 10] = False
    search_start = torch.ones(1, dtype=torch.long)
    target, _ = _future_2d_pose_target(
        teacher_pose,
        teacher_valid,
        num_steps=outputs["future_pose2d"].shape[1],
        search_start_index=search_start,
    )
    outputs["hand_selection_st"] = torch.tensor([[1.0, 0.0]])
    outputs["refined_active_wrist_path"] = target[:, :, 9] + 1
    outputs["coarse_selected_wrist_path"] = target[:, :, 9] + 1
    outputs["hand_route_support_fraction"] = torch.ones(1)
    losses = SkeletonFutureLoss(grounding_weight=0, transition_weight=0, view_weight=0)(
        outputs,
        torch.tensor([0]),
        future_pose2d=teacher_pose,
        future_pose2d_valid=teacher_valid,
        future_pose2d_search_start_index=search_start,
    )
    assert losses["hand_select"] == 0
    assert losses["hand_wrist"] > 0


def test_hand_wrist_loss_uses_soft_route_support_and_reports_weighted_counts() -> None:
    model = small_hand_model().eval()
    exo, pose, horizon, _ = past_inputs(model)
    outputs = model(exo, pose, horizon)
    teacher_pose = torch.zeros(2, 8, 17, 2)
    teacher_pose[..., 11, 0] = -1
    teacher_pose[..., 12, 0] = 1
    teacher_pose[..., 5, 0] = -0.5
    teacher_pose[..., 6, 0] = 0.5
    teacher_pose[..., 9, 0] = torch.arange(8)
    teacher_pose[..., 10, 0] = -torch.arange(8)
    teacher_valid = torch.ones(2, 8, 17, dtype=torch.bool)
    search_start = torch.ones(2, dtype=torch.long)
    target, _ = _future_2d_pose_target(
        teacher_pose,
        teacher_valid,
        num_steps=outputs["future_pose2d"].shape[1],
        search_start_index=search_start,
    )
    outputs["hand_selection_st"] = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    outputs["refined_active_wrist_path"] = target[:, :, 9].clone()
    outputs["refined_active_wrist_path"][1] += 1
    outputs["coarse_selected_wrist_path"] = outputs["refined_active_wrist_path"].clone()
    criterion = SkeletonFutureLoss(grounding_weight=0, transition_weight=0, view_weight=0)

    outputs["hand_route_support_fraction"] = torch.tensor([1.0, 0.1])
    soft = criterion(
        outputs,
        torch.tensor([0, 1]),
        future_pose2d=teacher_pose,
        future_pose2d_valid=teacher_valid,
        future_pose2d_search_start_index=search_start,
    )
    outputs["hand_route_support_fraction"] = torch.ones(2)
    full = criterion(
        outputs,
        torch.tensor([0, 1]),
        future_pose2d=teacher_pose,
        future_pose2d_valid=teacher_valid,
        future_pose2d_search_start_index=search_start,
    )

    assert soft["hand_wrist"] < full["hand_wrist"]
    assert soft["coarse_wrist_error_count"] < full["coarse_wrist_error_count"]


def test_hand_teacher_losses_are_masked_and_forecast_gradient_is_finite() -> None:
    model = small_hand_model().train()
    exo, pose, horizon, _ = past_inputs(model)
    outputs = model(exo, pose, horizon)
    teacher, valid = future_pose(batch=2)
    criterion = SkeletonFutureLoss(
        grounding_weight=0,
        transition_weight=0,
        view_weight=0,
    )
    losses = criterion(
        outputs,
        torch.tensor([0, 1]),
        future_pose2d=teacher[..., :2],
        future_pose2d_valid=valid,
        future_pose2d_search_start_index=torch.tensor([16, 16]),
    )
    losses["loss"].backward()
    gradient = model.hand_forecast.residual_head.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert torch.isfinite(losses["hand_select"])
    assert torch.isfinite(losses["hand_wrist"])
    assert torch.isfinite(losses["hand_semantic"])


def test_annotation_compute_flattens_only_inside_model_and_restores_four_horizons() -> None:
    model = small_model().eval()
    exo, pose, _, _ = past_inputs(model, batch=1)
    horizons = torch.tensor([[0.5, 1.0, 2.0, 4.0]])
    outputs = model(
        exo[:, None].expand(-1, 4, *exo.shape[1:]).contiguous(),
        pose[:, None].expand(-1, 4, *pose.shape[1:]).contiguous(),
        horizons,
    )
    assert outputs["logits"].shape == (1, 4, model.config.num_classes)
    losses = SkeletonFutureLoss(grounding_weight=0, transition_weight=0, view_weight=0)(
        outputs, torch.tensor([0])
    )
    assert torch.isfinite(losses["loss"])


def empty_object_mask(outputs: dict[str, torch.Tensor]) -> torch.Tensor:
    height, width = outputs["object_grid_size"].tolist()
    return torch.zeros(
        *outputs["object_logits"].shape[:2],
        height,
        width,
        device=outputs["object_logits"].device,
        dtype=outputs["object_logits"].dtype,
    )


def test_local_video_encoder_is_replaceable_without_changing_the_model() -> None:
    reference = small_model()
    local_video_encoder = AlternateLocalVideoEncoder(reference.config.video_dim)
    model = SkeletonFutureAnticipator(
        reference.config,
        scene_encoder=DINOv2Encoder(FakeDINOv2(), patch_size=8),
        local_video_encoder=local_video_encoder,
        class_text_embeddings=reference.class_text_embeddings,
    ).eval()
    exo, pose, horizon, _ = past_inputs(model)
    with torch.no_grad():
        outputs = model(exo, pose, horizon)
    assert local_video_encoder.last_input_shape == (4, 3, 8, 16, 16)
    assert outputs["tube_features"].shape == (2, 2, reference.config.video_dim)


def test_official_x3d_s_adapter_removes_classifier_and_applies_input_contract() -> None:
    backbone = OfficialStyleX3D()
    encoder = X3DFeatureEncoder.from_pytorchvideo_x3d_s(
        backbone,
        output_dim=24,
        input_fps=15,
    )
    outputs = encoder(torch.rand(2, 3, 40, 32, 48))
    assert isinstance(backbone.blocks[-1].proj, nn.Identity)
    assert backbone.stem.input_shape == (2, 3, 13, 182, 182)
    assert encoder.temporal_stride == 3
    assert outputs.shape == (2, 24)
    with pytest.raises(ValueError, match="at least 37 frames"):
        encoder(torch.rand(1, 3, 36, 32, 48))


def test_freeze_batchnorm_keeps_affine_trainable_and_other_layers_training() -> None:
    module = nn.Sequential(nn.Conv3d(3, 3, 1), nn.BatchNorm3d(3))
    module.train()
    freeze_batchnorm_running_stats(module)
    assert module[0].training
    assert not module[1].training
    assert module[1].weight.requires_grad and module[1].bias.requires_grad


@pytest.mark.parametrize(
    "kwargs",
    (
        {"num_classes": 0},
        {"num_joints": 10},
        {"fps": 0},
        {"skeleton_dim": 0},
        {"semantic_dim": 0},
        {"skeleton_dim": 33, "num_heads": 3},
        {"num_heads": 0},
        {"skeleton_layers": 0},
        {"future_layers": 0},
        {"mlp_ratio": 0},
        {"crop_size": 0},
        {"min_crop_fraction": 0.6, "crop_fraction": 0.5},
        {"dropout": 1.0},
        {"object_prior_sigma": 0.0},
        {"transition_prior_weight": float("nan")},
        {"min_pose_confidence": float("nan")},
        {"crop_fraction": float("nan")},
        {"slices": ()},
    ),
)
def test_config_rejects_invalid_model_contracts(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SkeletonFutureConfig(**{"num_classes": 1, **kwargs})


@pytest.mark.parametrize(
    "kwargs",
    (
        {"transition_weight": -1.0},
        {"semantic_weight": -1.0},
        {"semantic_multiscale_weight": -1.0},
        {"semantic_teacher_temperature": 0.0},
        {"semantic_coverage_weight": -1.0},
        {"minimum_temporal_entropy_fraction": -1.0},
        {"minimum_scale_entropy_fraction": 1.1},
        {"future_branch_weight": -1.0},
        {"grounding_weight": -1.0},
        {"grounding_mode_weight": -1.0},
        {"grounding_margin": -1.0},
        {"semantic_temperature": 0.0},
        {"view_weight": float("nan")},
        {"teacher_fps": 0.0},
        {"onset_threshold_z": 0.0},
        {"onset_min_speed": -1.0},
        {"onset_min_duration": 0.0},
        {"max_joint_gap_seconds": -1.0},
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
    paths = torch.zeros(1, 1, 1, 2)
    weights = torch.ones(1, 1, 1)
    with pytest.raises(ValueError, match="future_view"):
        router(
            torch.ones(1, 1, 2),
            torch.ones(1, 1, 1, 2),
            (1, 1),
            paths,
            weights,
        )
    with pytest.raises(ValueError, match="positive"):
        router(torch.ones(1, 2), torch.ones(1, 1, 1, 2), (0, 1), paths, weights)


def test_tube_cropper_resamples_variable_physical_scales_to_one_tensor_size() -> None:
    cropper = TubeCropper(crop_size=8, crop_fraction=0.5)
    video = torch.linspace(0, 1, 32)[None, None, None, None].expand(1, 2, 3, 32, 32)
    centers = torch.zeros(1, 2, 2)
    narrow = cropper(video, centers, torch.full((1, 2), 0.15))
    wide = cropper(video, centers, torch.full((1, 2), 0.5))
    assert narrow.shape == wide.shape == (1, 3, 2, 8, 8)
    assert narrow.var() < wide.var()


def test_tube_cropper_uses_pixel_square_crops_on_rectangular_frames() -> None:
    cropper = TubeCropper(crop_size=8, crop_fraction=0.5)
    y, x = torch.meshgrid(torch.arange(20), torch.arange(40), indexing="ij")
    video = torch.stack((x, y, torch.zeros_like(x))).float()[None, None]
    crop = cropper(video, torch.zeros(1, 1, 2), torch.full((1, 1), 0.5))
    x_span = crop[0, 0, 0, 0, -1] - crop[0, 0, 0, 0, 0]
    y_span = crop[0, 1, 0, -1, 0] - crop[0, 1, 0, 0, 0]
    assert x_span.item() == pytest.approx(y_span.item(), abs=1e-5)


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
            "future_pose_offsets": torch.zeros(
                intention.shape[0],
                onset.shape[1],
                17,
                2,
                device=intention.device,
                dtype=intention.dtype,
            ),
        }


def test_future_3d_teacher_recovers_first_part_onsets() -> None:
    pose, valid = future_pose(batch=1)
    membership = part_membership_matrix(coco17_parts(), 17)
    onset, observed, time_valid, supervised = future_3d_onset_target(
        pose,
        valid,
        membership,
        num_steps=15,
        boundary_index=torch.tensor([15.0]),
        search_start_index=torch.tensor([15.0]),
    )
    assert time_valid.any()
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
        boundary_index=torch.tensor([15.0]),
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
        boundary_index=torch.tensor([15.0]),
        search_start_index=torch.tensor([8.0]),
    )
    assert observed[0, 5]
    assert 1 <= onset[0, 5] <= 2  # search-relative bin; smoothing may shift one frame
    action_start_bin = round((15 - 8) * 45 / (45 - 8))
    assert onset[0, 5] < action_start_bin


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
        boundary_index=torch.full((32,), 15.0),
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
        boundary_index=torch.tensor([15.0]),
        search_start_index=torch.tensor([15.0]),
    )
    assert not events[0, :-1].any()
    assert events[0, -1]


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
        boundary_index=torch.tensor([30.0]),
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
        boundary_index=torch.tensor([15.0]),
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
    assert not outputs["past_body_route_supported"][0, 4:9].any()
    assert torch.all(outputs["past_body_centers"][0, 4:9] == 0)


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
        boundary_index=torch.tensor([30.0]),
        search_start_index=torch.tensor([15.0]),
        max_root_gap_seconds=0.1,
    )
    right_wrist = 5
    assert supervised[0, right_wrist]
    assert not events[0, right_wrist]
    search_bin = 0
    first_gap = torch.where(~time_valid[0, search_bin:, right_wrist])[0][0] + search_bin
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
        boundary_index=torch.tensor([30.0]),
        search_start_index=torch.tensor([15.0]),
    )
    assert not supervised.any()
    assert not events.any()


def test_short_joint_gap_is_interpolated_before_onset_search() -> None:
    pose = torch.zeros(1, 61, 17, 3)
    pose[:, :, 5, 0], pose[:, :, 6, 0] = -0.5, 0.5
    pose[:, :, 11, 0], pose[:, :, 12, 0] = -0.3, 0.3
    for frame in range(17, 61):
        pose[:, frame, 10, 0] = 0.1 * (frame - 16)
    valid = torch.ones(1, 61, 17, dtype=torch.bool)
    valid[:, 15, 10] = False
    membership = part_membership_matrix(coco17_parts(), 17)
    _, events, time_valid, supervised = future_3d_onset_target(
        pose,
        valid,
        membership,
        num_steps=15,
        boundary_index=torch.tensor([30.0]),
        search_start_index=torch.tensor([15.0]),
    )
    assert supervised[0, 5]
    assert events[0, 5]
    assert time_valid[0, :, 5].all()


def test_unrecoverable_gap_censors_before_binning_and_blocks_later_onset() -> None:
    pose = torch.zeros(1, 31, 17, 3)
    pose[:, :, 5, 0], pose[:, :, 6, 0] = -0.5, 0.5
    pose[:, :, 11, 0], pose[:, :, 12, 0] = -0.3, 0.3
    pose[:, 13:, 10, 0] = torch.arange(18) * 0.1
    valid = torch.ones(1, 31, 17, dtype=torch.bool)
    valid[:, 11, 10] = False  # frame 10 and 11 share bin 0 when num_steps=3
    membership = part_membership_matrix(coco17_parts(), 17)
    _, events, time_valid, supervised = future_3d_onset_target(
        pose,
        valid,
        membership,
        num_steps=3,
        boundary_index=torch.tensor([20.0]),
        search_start_index=torch.tensor([10.0]),
        max_joint_gap_seconds=0.0,
    )
    assert not supervised[0, 5]
    assert not time_valid[0, :, 5].any()
    assert not events[0, 5]


def test_10_fps_teacher_has_enough_baseline_for_supervision() -> None:
    pose = torch.zeros(1, 21, 17, 3)
    pose[:, :, 5, 0], pose[:, :, 6, 0] = -0.5, 0.5
    pose[:, :, 11, 0], pose[:, :, 12, 0] = -0.3, 0.3
    membership = part_membership_matrix(coco17_parts(), 17)
    _, _, _, supervised = future_3d_onset_target(
        pose,
        torch.ones(1, 21, 17, dtype=torch.bool),
        membership,
        num_steps=15,
        boundary_index=torch.tensor([10.0]),
        search_start_index=torch.tensor([5.0]),
        fps=10,
    )
    assert supervised.all()


def test_disappearing_joints_do_not_create_a_false_part_onset() -> None:
    pose = torch.zeros(1, 15, 17, 3)
    pose[:, :, 5, 0], pose[:, :, 6, 0] = -0.5, 0.5
    pose[:, :, 11, 0], pose[:, :, 12, 0] = -0.3, 0.3
    pose[:, :, 0, 1] = torch.arange(15) * 0.08
    valid = torch.ones(1, 15, 17, dtype=torch.bool)
    valid[:, 5:, 1:5] = False
    membership = part_membership_matrix(coco17_parts(), 17)
    _, events, _, supervised = future_3d_onset_target(
        pose,
        valid,
        membership,
        num_steps=6,
        boundary_index=torch.tensor([10.0]),
        search_start_index=torch.tensor([5.0]),
        fps=10,
    )
    assert supervised[0, 0]
    assert not events[0, 0]


def test_missing_3d_teacher_sample_is_masked_without_breaking_batch() -> None:
    pose, valid = future_pose(batch=2)
    valid[1] = False
    membership = part_membership_matrix(coco17_parts(), 17)
    _, events, time_valid, supervised = future_3d_onset_target(
        pose,
        valid,
        membership,
        num_steps=15,
        boundary_index=torch.full((2,), 15.0),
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
        boundary_index=torch.tensor([30.0]),
        search_start_index=torch.tensor([15.0]),
    )
    assert supervised[0, 5]
    assert not events[0, 5]
    search_bin = 0
    first_gap = torch.where(~time_valid[0, search_bin:, 5])[0][0] + search_bin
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
        clean_slice = model.skeleton_encoder._slice(clean_parts[0], clean_parts[2], spec, 0)
        missing_slice = model.skeleton_encoder._slice(missing_parts[0], missing_parts[2], spec, 0)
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
    assert not outputs["past_body_route_valid"][0, 6]
    expected = 0.5 * (outputs["past_body_centers"][0, 5] + outputs["past_body_centers"][0, 7])
    assert torch.allclose(outputs["past_body_centers"][0, 6], expected, atol=1e-6)


def test_root_token_and_soft_hierarchy_change_skeleton_features() -> None:
    model = small_model()
    frames = model.config.observation_frames
    static = torch.zeros(1, frames, 17, 3)
    static[..., 0] = torch.linspace(-0.5, 0.5, 17)
    static[:, :, 5, 0], static[:, :, 6, 0] = -0.25, 0.25
    static[:, :, 11, 0], static[:, :, 12, 0] = -0.2, 0.2
    static[..., 2] = 1
    moving = static.clone()
    moving[:, frames // 2 :, :, 0] += torch.linspace(0, 0.5, frames - frames // 2)[None, :, None]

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
        "past_body_centers": body_centers,
        "past_body_route_valid": torch.ones(1, 4, dtype=torch.bool),
        "object_centers": object_centers,
        "frame_part_weights": torch.full((1, 4, 10), 0.1),
        "future_hazard_logits": torch.zeros(1, 3, 11),
        "future_pose2d": torch.zeros(1, 3, 17, 2),
    }
    losses = SkeletonFutureLoss(
        semantic_weight=0,
        semantic_multiscale_weight=0,
        future_branch_weight=0,
        grounding_weight=0,
    )(outputs, torch.tensor([1]))
    assert torch.allclose(losses["smoothness"], torch.tensor(0.0))


def test_training_forward_loss_and_backward() -> None:
    model = small_model().train()
    exo, pose2d, horizon, future_ego = past_inputs(model)
    pose3d, valid3d = future_pose()
    outputs = model(exo, pose2d, horizon, future_ego)

    assert outputs["logits"].shape == (2, 7)
    assert outputs["semantic_embedding"].shape == (2, 48)
    assert torch.allclose(outputs["semantic_embedding"].norm(dim=-1), torch.ones(2), atol=1e-6)
    assert outputs["skeleton_logits"].shape == (2, 7)
    assert torch.allclose(
        outputs["logits"],
        outputs["semantic_embedding"] @ model.class_text_embeddings.T,
        atol=1e-6,
    )
    assert torch.allclose(
        outputs["skeleton_logits"],
        outputs["skeleton_semantic_embedding"] @ model.class_text_embeddings.T,
        atol=1e-6,
    )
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
    assert torch.allclose(outputs["frame_part_weights"].sum(dim=-1), torch.ones(2, 12), atol=1e-6)
    assert outputs["past_body_centers"].shape == (2, 12, 2)
    assert outputs["body_crop_scales"].shape == (2, 12)
    assert outputs["object_crop_scales"].shape == (2, 2)
    assert torch.all(outputs["body_crop_scales"] >= model.config.min_crop_fraction)
    assert torch.all(outputs["body_crop_scales"] <= model.config.crop_fraction)
    assert torch.all(outputs["object_crop_scales"] >= model.config.min_crop_fraction)
    assert torch.all(outputs["object_crop_scales"] <= model.config.crop_fraction)
    assert outputs["future_pose2d"].shape == (2, 6, 17, 2)
    assert outputs["future_part_paths"].shape == (2, 6, 10, 2)
    assert outputs["future_path_activity"].shape == (2, 6, 10)
    assert outputs["object_centers"].shape == (2, 2, 2)
    assert outputs["object_attention"].shape == (2, 2, 16)
    assert outputs["object_logits"].shape == (2, 2, 16)
    assert outputs["object_grid_size"].tolist() == [4, 4]
    assert outputs["semantic_query"].shape == (2, 48)
    assert outputs["scale_semantics"].shape == (2, 3, 48)
    assert outputs["token_attention_logits"].shape == outputs["token_attention"].shape
    assert outputs["token_scale_ids"].shape == outputs["token_attention"].shape[1:]
    assert outputs["token_time_centers"].shape == outputs["token_attention"].shape[1:]
    assert outputs["tube_features"].shape == (2, 2, 24)

    pose2d_teacher = pose3d[..., :2].tanh()
    interaction_object_mask = empty_object_mask(outputs)
    interaction_object_mask[..., 0, 0] = 1
    losses = SkeletonFutureLoss(grounding_weight=0.2)(
        outputs,
        torch.tensor([1, 4]),
        future_pose3d=pose3d,
        future_pose3d_valid=valid3d,
        future_pose3d_boundary_index=torch.full((2,), 15.0),
        future_pose3d_search_start_index=torch.full((2,), 15.0),
        future_pose2d=pose2d_teacher,
        future_pose2d_valid=valid3d,
        future_pose2d_search_start_index=torch.full((2,), 15.0),
        interaction_object_mask=interaction_object_mask,
    )
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    assert losses["transition"] > 0
    assert losses["trajectory"] > 0
    assert losses["semantic"] > 0
    assert losses["semantic_multiscale"] > 0
    assert losses["future_branch"] > 0
    assert losses["grounding"] > 0
    assert losses["order"] > 0
    assert losses["hierarchy"] > 0
    assert model.skeleton_encoder.joint_projection[0].weight.grad is not None
    assert model.skeleton_encoder.root_projection[0].weight.grad is not None
    assert model.skeleton_encoder.hierarchy_parent_gate.grad is not None
    assert model.future_transition.part_head[1].weight.grad is not None
    assert model.future_transition.pose_head[1].weight.grad is not None
    assert model.transition_fusion[1].weight.grad is not None
    assert model.future_predictor.output_projection[1].weight.grad is not None
    assert model.object_router.query_projection.weight.grad is not None
    assert model.local_video_encoder.backbone[0].weight.grad is not None
    assert model.semantic_projector[1].weight.grad is not None
    assert model.skeleton_encoder.token_semantic_projection[1].weight.grad is not None
    assert all(parameter.grad is None for parameter in model.scene_encoder.parameters())


def test_model_requires_valid_class_text_prototypes_and_has_no_classifiers() -> None:
    model = small_model()
    assert not hasattr(model, "classifier")
    assert not hasattr(model.skeleton_encoder, "skeleton_classifier")
    with pytest.raises(ValueError, match="zero vectors"):
        SkeletonFutureAnticipator(
            model.config,
            scene_encoder=DINOv2Encoder(FakeDINOv2(), patch_size=8),
            local_video_encoder=X3DFeatureEncoder(fake_x3d(), output_dim=24),
            class_text_embeddings=torch.zeros(model.config.num_classes, model.config.semantic_dim),
        )


def test_zero_future_offset_is_anchored_to_each_last_valid_joint() -> None:
    model = small_model().eval()
    exo, pose, horizon, _ = past_inputs(model, batch=1)
    pose[:, -1, 10, 2] = 0
    with torch.no_grad():
        model.future_transition.pose_head[1].weight.zero_()
        model.future_transition.pose_head[1].bias.zero_()
        outputs = model(exo, pose, horizon)
    expected = pose[:, -1, :, :2].clone()
    expected[:, 10] = pose[:, -2, 10, :2]
    assert torch.allclose(
        outputs["future_pose2d"],
        expected[:, None].expand(-1, model.config.future_transition_steps, -1, -1),
        atol=1e-6,
    )


def test_out_of_frame_future_pose_keeps_pose_head_gradients() -> None:
    model = small_model().train()
    exo, pose, horizon, _ = past_inputs(model, batch=1)
    pose[:, -1, :, :2] = 0.8
    with torch.no_grad():
        model.future_transition.pose_head[1].weight.zero_()
        model.future_transition.pose_head[1].bias.fill_(1.5)
    outputs = model(exo, pose, horizon)
    assert (outputs["future_pose2d"] > 2).any()
    outputs["future_pose2d"].square().mean().backward()
    gradient = model.future_transition.pose_head[1].bias.grad
    assert gradient is not None and gradient.abs().sum() > 0


def test_semantic_similarity_refines_horizon_time_attention() -> None:
    model = small_model().eval()
    _, pose, horizon, _ = past_inputs(model, batch=1)
    captured: dict[str, torch.Tensor] = {}
    hook = model.skeleton_encoder.order_encoder.register_forward_hook(
        lambda _module, _inputs, output: captured.__setitem__("encoded", output)
    )
    with torch.no_grad():
        result = model.skeleton_encoder(pose, horizon)
    hook.remove()

    encoded = captured["encoded"]
    valid = result["token_valid"]
    horizon_logits = (
        torch.einsum("bd,bnd->bn", model.skeleton_encoder.horizon_embedding(horizon), encoded)
        / model.config.skeleton_dim**0.5
    )
    horizon_logits = horizon_logits.masked_fill(~valid, torch.finfo(horizon_logits.dtype).min)
    horizon_attention = horizon_logits.softmax(dim=-1)
    token_semantics = torch.nn.functional.normalize(
        model.skeleton_encoder.token_semantic_projection(encoded), dim=-1
    )
    semantic_query = torch.nn.functional.normalize(
        torch.einsum("bn,bne->be", horizon_attention, token_semantics), dim=-1
    )
    expected = (
        (horizon_logits + torch.einsum("bne,be->bn", token_semantics, semantic_query))
        .masked_fill(~valid, torch.finfo(horizon_logits.dtype).min)
        .softmax(dim=-1)
    )
    assert torch.allclose(result["token_attention"], expected, atol=1e-6)
    assert not torch.allclose(result["token_attention"], horizon_attention)


def test_batch_one_view_teacher_has_gradient() -> None:
    model = small_model().train()
    exo, pose2d, horizon, future_ego = past_inputs(model, batch=1)
    pose3d, valid3d = future_pose(batch=1)
    outputs = model(exo, pose2d, horizon, future_ego)
    losses = SkeletonFutureLoss(
        semantic_weight=0,
        semantic_multiscale_weight=0,
        future_branch_weight=0,
        grounding_weight=0,
    )(
        outputs,
        torch.tensor([1]),
        future_pose3d=pose3d,
        future_pose3d_valid=valid3d,
        future_pose3d_boundary_index=torch.tensor([15.0]),
        future_pose3d_search_start_index=torch.tensor([15.0]),
    )
    losses["loss"].backward()
    assert losses["view"] > 0
    assert model.future_predictor.output_projection[1].weight.grad.norm() > 0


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
    losses = SkeletonFutureLoss(
        semantic_weight=0,
        semantic_multiscale_weight=0,
        future_branch_weight=0,
        grounding_weight=0,
    )(original, torch.tensor([1, 2]))
    assert torch.isfinite(losses["loss"])

    without_teacher = model(exo, pose2d, horizon)
    no_view_losses = SkeletonFutureLoss(
        view_weight=0,
        semantic_weight=0,
        semantic_multiscale_weight=0,
        future_branch_weight=0,
        grounding_weight=0,
    )(without_teacher, torch.tensor([1, 2]))
    assert no_view_losses["view"] == 0

    invalid_valid_frame = future.clone()
    invalid_valid_frame[0, 0] = float("nan")
    with pytest.raises(ValueError, match="valid future ego"):
        model(exo, pose2d, horizon, invalid_valid_frame, valid)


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
    with pytest.raises(ValueError, match="at least 0.5"):
        model(exo, pose, torch.tensor([0.25]))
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
            boundary_index=torch.tensor([15.0]),
            search_start_index=torch.tensor([15.0]),
            fps=float("nan"),
        )
    with pytest.raises(ValueError, match="boolean"):
        future_3d_onset_target(
            pose3d,
            valid3d.float(),
            membership,
            num_steps=15,
            boundary_index=torch.tensor([15.0]),
            search_start_index=torch.tensor([15.0]),
        )
    with pytest.raises(ValueError, match="COCO-17"):
        future_3d_onset_target(
            pose3d[:, :, :12],
            valid3d[:, :, :12],
            membership[:, :12],
            num_steps=15,
            boundary_index=torch.tensor([15.0]),
            search_start_index=torch.tensor([15.0]),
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
    assert torch.allclose(outputs["past_body_centers"], baseline["past_body_centers"])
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
    assert outputs["logits"].dtype == model.semantic_projector[1].weight.dtype
    assert outputs["teacher_view"].dtype == model.semantic_projector[1].weight.dtype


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
    assert torch.allclose(eval_outputs["object_attention"].sum(dim=-1), torch.ones(2, 2))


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
    routed = router(
        torch.tensor([[1.0, 0.0]]),
        patches,
        (1, 5),
        torch.tensor([[[[-0.8, 0.0], [0.8, 0.0]]]]),
        torch.ones(1, 1, 2),
    )
    assert torch.allclose(routed["attention"][0, 0, [0, 4]], torch.tensor([0.5, 0.5]), atol=1e-3)
    assert routed["spatial_prior"][0, 0, 0] > routed["spatial_prior"][0, 0, 2]
    assert routed["spatial_prior"][0, 0, 4] > routed["spatial_prior"][0, 0, 2]
    assert routed["centers"][0, 0, 0] < -0.7
    routed["centers"][0, 0, 0].backward()
    assert patches.grad[0, 0, 4].abs().sum() > 1e-6


def test_object_router_uses_body_motion_as_a_spatial_prior() -> None:
    router = ObjectRouter(visual_dim=2, temperature=0.1, local_radius=0)
    with torch.no_grad():
        router.query_projection.weight.copy_(torch.eye(2))
        router.query_projection.bias.zero_()
        router.key_projection.weight.copy_(torch.eye(2))
        router.key_projection.bias.zero_()
    patches = torch.tensor([[[[1.0, 0.0]] * 5]]).expand(2, -1, -1, -1).clone()
    routed = router(
        torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        patches,
        (1, 5),
        torch.tensor([[[[-0.8, 0.0]]], [[[0.8, 0.0]]]]),
        torch.ones(2, 1, 1),
    )
    assert routed["centers"][0, 0, 0] < -0.5
    assert routed["centers"][1, 0, 0] > 0.5


def test_object_router_zero_spread_keeps_gradients_finite() -> None:
    router = ObjectRouter(visual_dim=2, local_radius=0)
    patches = torch.ones(1, 1, 1, 2, requires_grad=True)
    paths = torch.zeros(1, 1, 1, 2, requires_grad=True)
    routed = router(
        torch.ones(1, 2),
        patches,
        (1, 1),
        paths,
        torch.ones(1, 1, 1),
    )

    routed["spread"].sum().backward()

    assert torch.isfinite(patches.grad).all()
    assert torch.isfinite(paths.grad).all()


def test_object_router_spatial_prior_uses_isotropic_pixel_distance() -> None:
    router = ObjectRouter(visual_dim=2, temperature=0.1)
    with torch.no_grad():
        router.query_projection.weight.copy_(torch.eye(2))
        router.query_projection.bias.zero_()
        router.key_projection.weight.copy_(torch.eye(2))
        router.key_projection.bias.zero_()
    routed = router(
        torch.tensor([[1.0, 0.0]]),
        torch.tensor([[[[1.0, 0.0]] * 8]]),
        (2, 4),
        torch.tensor([[[[-0.75, -0.5]]]]),
        torch.ones(1, 1, 1),
    )
    assert torch.allclose(
        routed["spatial_prior"][0, 0, 1],
        routed["spatial_prior"][0, 0, 4],
        atol=1e-6,
    )


def test_object_router_excludes_invalid_padding_from_attention_and_center() -> None:
    router = ObjectRouter(visual_dim=2, temperature=0.1, local_radius=1)
    with torch.no_grad():
        router.query_projection.weight.copy_(torch.eye(2))
        router.query_projection.bias.zero_()
        router.key_projection.weight.copy_(torch.eye(2))
        router.key_projection.bias.zero_()
    routed = router(
        torch.tensor([[1.0, 0.0]]),
        torch.tensor([[[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]]]),
        (1, 3),
        torch.tensor([[[[-0.8, 0.0], [0.8, 0.0]]]]),
        torch.ones(1, 1, 2),
        torch.tensor([[False, True, False]]),
    )

    assert torch.equal(routed["attention"][0, 0, [0, 2]], torch.zeros(2))
    assert torch.allclose(routed["attention"][0, 0, 1], torch.tensor(1.0))
    assert torch.allclose(routed["centers"][0, 0], torch.tensor([0.0, 0.0]))


def test_object_router_requires_one_valid_patch_per_sample() -> None:
    router = ObjectRouter(visual_dim=2)
    with pytest.raises(ValueError, match="at least one valid"):
        router(
            torch.ones(1, 2),
            torch.ones(1, 1, 2, 2),
            (1, 2),
            torch.zeros(1, 1, 1, 2),
            torch.ones(1, 1, 1),
            torch.zeros(1, 2, dtype=torch.bool),
        )


def test_future_view_uses_scene_timestamps() -> None:
    predictor = small_model().future_predictor.eval()
    skeleton_tokens = torch.randn(1, 3, 32)
    intention = torch.randn(1, 32)
    scene = torch.randn(1, 4, 32)
    scene_times = torch.linspace(-3, 0, 4)
    horizon = torch.ones(1)
    token_valid = torch.ones(1, 3, dtype=torch.bool)
    with torch.no_grad():
        forward = predictor(skeleton_tokens, intention, scene, scene_times, horizon, token_valid)
        reversed_scene = predictor(
            skeleton_tokens,
            intention,
            scene.flip(1),
            scene_times,
            horizon,
            token_valid,
        )
    assert not torch.allclose(forward, reversed_scene, atol=1e-6)


def test_semantic_fusion_has_no_direct_transition_or_scene_bypass() -> None:
    model = small_model()
    expected = 2 * model.config.video_dim + 2 * model.config.skeleton_dim
    assert model.fusion[0].normalized_shape == (expected,)


def test_semantic_loss_uses_soft_prototype_similarity_and_trains_every_scale() -> None:
    model = small_model().eval()
    exo, pose, horizon, _ = past_inputs(model, batch=1)
    base = model(exo, pose, horizon)
    base["semantic_query"].retain_grad()
    base["scale_semantics"].retain_grad()
    criterion = SkeletonFutureLoss(
        semantic_weight=0,
        semantic_multiscale_weight=1,
        skeleton_weight=0,
        future_branch_weight=0,
        grounding_weight=0,
        view_weight=0,
        transition_weight=0,
        trajectory_weight=0,
        order_weight=0,
        hierarchy_weight=0,
        smoothness_weight=0,
    )
    loss = criterion(base, torch.tensor([0]))["semantic_multiscale"]
    loss.backward()
    assert base["semantic_query"].grad is not None
    assert base["scale_semantics"].grad is not None
    assert base["semantic_query"].grad.abs().sum() > 0
    assert (base["scale_semantics"].grad.abs().sum(dim=-1) > 0).all()

    prototypes = base["class_text_embeddings"].clone()
    prototypes[1] = torch.nn.functional.normalize(prototypes[0] + 0.1 * prototypes[1], dim=0)
    similar = dict(base)
    similar["class_text_embeddings"] = prototypes
    similar["semantic_query"] = prototypes[1][None].expand_as(base["semantic_query"])
    similar["scale_semantics"] = prototypes[1][None, None].expand_as(base["scale_semantics"])
    unrelated = dict(similar)
    unrelated["semantic_query"] = prototypes[2][None].expand_as(base["semantic_query"])
    unrelated["scale_semantics"] = prototypes[2][None, None].expand_as(base["scale_semantics"])
    assert (
        criterion(similar, torch.tensor([0]))["semantic_contrast"]
        < criterion(unrelated, torch.tensor([0]))["semantic_contrast"]
    )

    first_scale_logits = torch.full_like(base["token_attention_logits"], -20.0)
    first_scale_logits[:, base["token_scale_ids"] == 0] = 0
    attended_correct = dict(similar, token_attention_logits=first_scale_logits)
    attended_correct["scale_semantics"] = (
        prototypes[2][None, None].expand_as(base["scale_semantics"]).clone()
    )
    attended_correct["scale_semantics"][:, 0] = prototypes[1]
    attended_wrong = dict(attended_correct)
    attended_wrong["scale_semantics"] = (
        prototypes[1][None, None].expand_as(base["scale_semantics"]).clone()
    )
    attended_wrong["scale_semantics"][:, 0] = prototypes[2]
    assert (
        criterion(attended_correct, torch.tensor([0]))["semantic_contrast"]
        < criterion(attended_wrong, torch.tensor([0]))["semantic_contrast"]
    )


def test_semantic_coverage_penalizes_attention_confined_to_recent_time() -> None:
    model = small_model().eval()
    exo, pose, horizon, _ = past_inputs(model, batch=1)
    with torch.no_grad():
        outputs = model(exo, pose, horizon)
    criterion = SkeletonFutureLoss(
        semantic_weight=0,
        semantic_multiscale_weight=1,
        semantic_coverage_weight=1,
        skeleton_weight=0,
        future_branch_weight=0,
        grounding_weight=0,
        view_weight=0,
        transition_weight=0,
        trajectory_weight=0,
        order_weight=0,
        hierarchy_weight=0,
        smoothness_weight=0,
    )
    valid = outputs["token_valid"]
    scale_ids = outputs["token_scale_ids"]
    time_centers = outputs["token_time_centers"]
    collapsed_logits = torch.full_like(outputs["token_attention_logits"], -20.0)
    recent = torch.zeros_like(valid)
    for scale_index in range(outputs["scale_semantics"].shape[1]):
        scale = scale_ids == scale_index
        recent_center = time_centers[scale].max()
        recent |= valid & scale[None] & (time_centers[None] == recent_center)
    collapsed_logits[recent] = 0.0
    collapsed_logits.requires_grad_()
    collapsed = dict(outputs, token_attention_logits=collapsed_logits)
    collapsed_losses = criterion(collapsed, torch.tensor([0]))
    collapsed_coverage = collapsed_losses["semantic_temporal_coverage"]
    collapsed_coverage.backward()

    balanced = dict(outputs, token_attention_logits=torch.zeros_like(collapsed_logits))
    balanced_losses = criterion(balanced, torch.tensor([0]))
    assert collapsed_losses["semantic_temporal_coverage"] > 0
    assert collapsed_losses["semantic_scale_coverage"] == 0
    assert balanced_losses["semantic_temporal_coverage"] == 0
    assert balanced_losses["semantic_scale_coverage"] == 0
    assert collapsed_logits.grad is not None
    assert collapsed_logits.grad[recent].sum() > 0
    assert collapsed_logits.grad[valid & ~recent].sum() < 0


def test_future_branch_and_object_grounding_have_direct_objectives() -> None:
    torch.manual_seed(19)
    model = small_model().train()
    exo, pose, horizon, _ = past_inputs(model, batch=1)
    outputs = model(exo, pose, horizon)
    object_mask = empty_object_mask(outputs)
    object_mask[..., 0, 0] = 1
    losses = SkeletonFutureLoss(
        semantic_weight=0,
        semantic_multiscale_weight=0,
        skeleton_weight=0,
        future_branch_weight=1,
        grounding_weight=1,
        view_weight=0,
        transition_weight=0,
        trajectory_weight=0,
        order_weight=0,
        hierarchy_weight=0,
        smoothness_weight=0,
    )(outputs, torch.tensor([1]), interaction_object_mask=object_mask)
    losses["loss"].backward()
    local_gradient = model.local_video_encoder.backbone[0].weight.grad
    route_gradient = model.object_router.key_projection.weight.grad
    assert losses["future_branch"] > 0 and losses["grounding"] > 0
    assert local_gradient is not None and local_gradient.abs().sum() > 0
    assert route_gradient is not None and route_gradient.abs().sum() > 0


def test_grounding_objective_cannot_silently_train_without_a_mask() -> None:
    model = small_model().eval()
    exo, pose, horizon, _ = past_inputs(model, batch=1)
    with torch.no_grad():
        outputs = model(exo, pose, horizon)
    criterion = SkeletonFutureLoss(
        semantic_weight=0,
        semantic_multiscale_weight=0,
        skeleton_weight=0,
        future_branch_weight=0,
        grounding_weight=1,
        view_weight=0,
        transition_weight=0,
        trajectory_weight=0,
        order_weight=0,
        hierarchy_weight=0,
        smoothness_weight=0,
    )
    with pytest.raises(ValueError, match="interaction_object_mask is required"):
        criterion(outputs, torch.tensor([1]))
    wrong_grid = torch.zeros(*outputs["object_logits"].shape[:2], 2, 8)
    with pytest.raises(ValueError, match="exact grid"):
        criterion(outputs, torch.tensor([1]), interaction_object_mask=wrong_grid)


def test_grounding_keeps_gradients_for_tiny_positive_mass_and_penalizes_wrong_mode() -> None:
    model = small_model().eval()
    exo, pose, horizon, _ = past_inputs(model, batch=1)
    with torch.no_grad():
        outputs = model(exo, pose, horizon)
    logits = torch.full_like(outputs["object_logits"], -30.0)
    logits[..., 0] = 0
    logits.requires_grad_()
    outputs["object_logits"] = logits
    object_mask = empty_object_mask(outputs)
    object_mask.flatten(2)[..., 1:5] = 1
    criterion = SkeletonFutureLoss(
        semantic_weight=0,
        semantic_multiscale_weight=0,
        skeleton_weight=0,
        future_branch_weight=0,
        grounding_weight=1,
        view_weight=0,
        transition_weight=0,
        trajectory_weight=0,
        order_weight=0,
        hierarchy_weight=0,
        smoothness_weight=0,
    )
    losses = criterion(outputs, torch.tensor([1]), interaction_object_mask=object_mask)
    losses["loss"].backward()
    assert losses["grounding_mass"] > 20
    assert losses["grounding_mode"] > 0
    assert logits.grad is not None and logits.grad[..., 1:5].abs().sum() > 0


def test_grounding_ignores_invisible_frames_and_handles_an_all_invalid_batch() -> None:
    model = small_model().eval()
    exo, pose, horizon, _ = past_inputs(model, batch=1)
    with torch.no_grad():
        outputs = model(exo, pose, horizon)
    logits = outputs["object_logits"].detach().clone().requires_grad_()
    outputs["object_logits"] = logits
    object_mask = empty_object_mask(outputs)
    object_mask[:, 0, 0, 0] = 1
    criterion = SkeletonFutureLoss(
        semantic_weight=0,
        semantic_multiscale_weight=0,
        skeleton_weight=0,
        future_branch_weight=0,
        grounding_weight=1,
        view_weight=0,
        transition_weight=0,
        trajectory_weight=0,
        order_weight=0,
        hierarchy_weight=0,
        smoothness_weight=0,
    )
    visible = torch.tensor([[True, False]])
    losses = criterion(
        outputs,
        torch.tensor([1]),
        interaction_object_mask=object_mask,
        interaction_object_valid=visible,
    )
    losses["loss"].backward()
    assert losses["grounding_valid_count"] == 1
    assert logits.grad is not None and logits.grad[:, 0].abs().sum() > 0
    assert logits.grad[:, 1].abs().sum() == 0

    all_invalid = criterion(
        outputs,
        torch.tensor([1]),
        interaction_object_mask=torch.zeros_like(object_mask),
        interaction_object_valid=torch.zeros_like(visible),
    )
    assert torch.isfinite(all_invalid["grounding"])
    assert all_invalid["grounding"] == 0
    assert all_invalid["grounding_valid_count"] == 0


def test_grounding_uses_soft_teacher_confidence_weights() -> None:
    model = small_model().eval()
    exo, pose, horizon, _ = past_inputs(model, batch=1)
    with torch.no_grad():
        outputs = model(exo, pose, horizon)
    logits = torch.zeros_like(outputs["object_logits"])
    logits[:, 0, 0] = 4
    logits[:, 1, 1] = 4
    outputs["object_logits"] = logits
    object_mask = empty_object_mask(outputs)
    object_mask[:, :, 0, 0] = 1
    criterion = SkeletonFutureLoss(
        semantic_weight=0,
        semantic_multiscale_weight=0,
        skeleton_weight=0,
        future_branch_weight=0,
        grounding_weight=1,
        view_weight=0,
        transition_weight=0,
        trajectory_weight=0,
        order_weight=0,
        hierarchy_weight=0,
        smoothness_weight=0,
    )
    valid = torch.ones(1, 2, dtype=torch.bool)
    equal = criterion(
        outputs,
        torch.tensor([1]),
        interaction_object_mask=object_mask,
        interaction_object_valid=valid,
        interaction_object_confidence=torch.ones(1, 2),
    )["grounding"]
    weighted = criterion(
        outputs,
        torch.tensor([1]),
        interaction_object_mask=object_mask,
        interaction_object_valid=valid,
        interaction_object_confidence=torch.tensor([[1.0, 0.1]]),
    )["grounding"]
    assert weighted < equal


def test_grounding_preserves_absolute_teacher_reliability() -> None:
    model = small_model().eval()
    exo, pose, horizon, _ = past_inputs(model, batch=1)
    with torch.no_grad():
        base_outputs = model(exo, pose, horizon)
    criterion = SkeletonFutureLoss(
        semantic_weight=0,
        semantic_multiscale_weight=0,
        skeleton_weight=0,
        future_branch_weight=0,
        grounding_weight=1,
        view_weight=0,
        transition_weight=0,
        trajectory_weight=0,
        order_weight=0,
        hierarchy_weight=0,
        smoothness_weight=0,
    )
    valid = torch.tensor([[True, False]])

    def loss_and_gradient(confidence: float) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = dict(base_outputs)
        logits = torch.zeros_like(base_outputs["object_logits"], requires_grad=True)
        outputs["object_logits"] = logits
        object_mask = empty_object_mask(outputs)
        object_mask[:, 0, 0, 0] = confidence
        loss = criterion(
            outputs,
            torch.tensor([1]),
            interaction_object_mask=object_mask,
            interaction_object_valid=valid,
            interaction_object_confidence=torch.tensor([[confidence, 0.0]]),
        )["grounding"]
        loss.backward()
        return loss.detach(), logits.grad.detach().norm()

    high_loss, high_gradient = loss_and_gradient(1.0)
    low_loss, low_gradient = loss_and_gradient(0.1)
    assert low_loss == pytest.approx(float(high_loss) * 0.1)
    assert low_gradient == pytest.approx(float(high_gradient) * 0.1)


def test_action_semantics_train_the_future_path_through_routed_pixels() -> None:
    torch.manual_seed(11)
    model = small_model().train()
    exo, pose, horizon, _ = past_inputs(model)
    outputs = model(exo, pose, horizon)
    torch.nn.functional.cross_entropy(outputs["logits"] / 0.07, torch.tensor([1, 4])).backward()

    pose_gradient = model.future_transition.pose_head[1].weight.grad
    route_gradient = model.object_router.key_projection.weight.grad
    assert pose_gradient is not None and pose_gradient.abs().sum() > 0
    assert route_gradient is not None and route_gradient.abs().sum() > 0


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
