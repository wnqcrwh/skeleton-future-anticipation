from pathlib import Path

import pytest
import torch

from skeleton_future_anticipation.ego_exo4d import (
    load_take_streams,
)
from skeleton_future_anticipation.spatial import (
    ExoCameraCalibration,
    ExoSpatialTransform,
    SpatialFrameContract,
    load_exo_camera_calibration,
    normalized_xy_to_isotropic,
    patch_valid_mask,
    resolve_exo_calibration_camera_uid,
)

FIXTURES = Path(__file__).parent / "fixtures/ego_exo4d"


def test_normalized_xy_metric_matches_equal_pixel_displacements() -> None:
    displacements = torch.tensor([[0.5, 0.0], [0.0, 1.0]])
    isotropic = normalized_xy_to_isotropic(displacements, image_size=(2, 4))
    assert torch.equal(isotropic.norm(dim=-1), torch.ones(2))


def test_real_downloaded_gopro_calibration_is_parsed() -> None:
    calibration = load_exo_camera_calibration(FIXTURES / "gopro_calibs.csv", 110, "cam02")
    assert calibration.camera_name == "gp02"
    assert calibration.frame_index == 110
    assert calibration.image_size == (2160, 3840)
    assert calibration.intrinsics.shape == (3, 3)

    streams = load_take_streams(FIXTURES / "minimal_take_metadata.json")
    assert streams["take"].exo_calibration == Path("takes/take/trajectory/gopro_calibs.csv")


def test_spatial_point_frame_and_box_transforms_share_letterbox_geometry() -> None:
    contract = SpatialFrameContract(output_height=8, output_width=8)
    calibration = ExoCameraCalibration(
        camera_name="cam02",
        frame_index=0,
        intrinsics=torch.eye(3, dtype=torch.float64),
        distortion_coeffs=torch.zeros(4, dtype=torch.float64),
        image_size=(4, 8),
    )
    transform = ExoSpatialTransform(calibration, contract)
    point = torch.tensor([3.0, 1.0])
    assert torch.equal(transform.transform_points(point), torch.tensor([3.0, 3.0]))
    expected_normalized = torch.tensor([2 * 3 / 7 - 1, 2 * 3 / 7 - 1])
    assert torch.allclose(transform.normalize_points(point), expected_normalized)

    box = torch.tensor([[2.0, 0.0, 4.0, 2.0]])
    assert torch.equal(transform.transform_boxes(box), torch.tensor([[2.0, 2.0, 4.0, 4.0]]))

    frame = torch.zeros(1, 3, 4, 8)
    frame[0, :, 1, 3] = 1
    transformed = transform.transform_frames(frame)
    assert transformed.shape == (1, 3, 8, 8)
    assert transformed[0, 0].argmax().item() == 3 * 8 + 3


def test_default_model_canvas_uses_w_minus_one_normalization() -> None:
    calibration = load_exo_camera_calibration(FIXTURES / "gopro_calibs.csv", 110, "cam02")
    transform = ExoSpatialTransform(calibration)
    normalized = transform.normalize_points(torch.tensor([1920.0, 1080.0]))
    assert normalized[0] == pytest.approx(2 * 392 / 783 - 1, abs=1e-6)
    assert normalized[1] == pytest.approx(0.0)
    assert SpatialFrameContract.from_mapping(transform.contract.to_dict()) == transform.contract


def test_non_csv_calibration_is_rejected(tmp_path: Path) -> None:
    calibration = tmp_path / "old.json"
    calibration.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="gopro_calibs.csv"):
        load_exo_camera_calibration(calibration, 0, "cam02")


def test_take_root_calibration_path() -> None:
    streams = load_take_streams(FIXTURES / "minimal_take_metadata.json")
    assert streams["take"].exo_calibration == Path("takes/take/trajectory/gopro_calibs.csv")


def test_cam_camera_resolves_matching_gp_uid() -> None:
    calibration = load_exo_camera_calibration(FIXTURES / "gopro_calibs.csv", 0, "cam02")
    assert calibration.camera_name == "gp02"


def test_unknown_calibration_camera_fails() -> None:
    with pytest.raises(ValueError, match="missing"):
        load_exo_camera_calibration(FIXTURES / "gopro_calibs.csv", 0, "cam04")


def test_ambiguous_calibration_camera_fails() -> None:
    with pytest.raises(ValueError, match="ambiguous"):
        resolve_exo_calibration_camera_uid("cam02", ("gp02", "gp002"))


def _assert_fisheye_alignment(camera: str, image_size: tuple[int, int]) -> None:
    calibration = load_exo_camera_calibration(FIXTURES / "fisheye_calibs.csv", 0, camera)
    assert calibration.image_size == image_size
    height, width = image_size
    assert calibration.intrinsics[0, 2] == width / 2
    assert calibration.intrinsics[1, 2] == height / 2
    assert calibration.distortion_coeffs.abs().max() > 0

    transform = ExoSpatialTransform(
        calibration,
        SpatialFrameContract(output_height=64, output_width=64),
    )
    point = torch.tensor([0.72 * width, 0.35 * height])
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    gaussian = torch.exp(-((x - point[0]) ** 2 + (y - point[1]) ** 2) / 4)
    frame = gaussian.expand(1, 3, height, width).clone()
    transformed_frame = transform.transform_frames(frame)
    transformed_point = transform.transform_points(point)
    peak = transformed_frame[0, 0].argmax()
    peak_point = torch.tensor([peak % 64, peak // 64], dtype=torch.float32)
    assert transformed_frame.shape == (1, 3, 64, 64)
    assert torch.allclose(peak_point, transformed_point, atol=2.0)

    scale, top, left, _, _ = transform.letterbox_parameters(image_size)
    letterboxed_without_undistortion = point * scale + point.new_tensor((left, top))
    assert not torch.allclose(transformed_point, letterboxed_without_undistortion, atol=0.05)

    box = torch.tensor([[point[0] - 4, point[1] - 3, point[0] + 4, point[1] + 3]])
    corners = torch.tensor(
        [
            [box[0, 0], box[0, 1]],
            [box[0, 2], box[0, 1]],
            [box[0, 2], box[0, 3]],
            [box[0, 0], box[0, 3]],
        ]
    )
    transformed_corners = transform.transform_points(corners)
    expected_box = torch.cat(
        (transformed_corners.amin(dim=0), transformed_corners.amax(dim=0))
    ).unsqueeze(0)
    assert torch.allclose(transform.transform_boxes(box), expected_box)


def test_landscape_fisheye_frame_point_alignment() -> None:
    _assert_fisheye_alignment("cam02", (48, 64))


def test_vertical_fisheye_frame_point_alignment() -> None:
    _assert_fisheye_alignment("cam03", (64, 48))


def test_vertical_letterbox_padding_is_invalid() -> None:
    calibration = load_exo_camera_calibration(FIXTURES / "fisheye_calibs.csv", 0, "cam03")
    transform = ExoSpatialTransform(
        calibration,
        SpatialFrameContract(output_height=64, output_width=64),
    )
    pixel_valid = transform.valid_pixel_mask()
    patches = patch_valid_mask(pixel_valid, 8)
    transformed_support = transform.transform_frames(torch.ones(1, 3, 64, 48))[0, 0] > 0.5

    assert pixel_valid[:, :8].sum() == 0
    assert torch.equal(pixel_valid, transformed_support)
    assert not pixel_valid[:, 8:56].all()
    assert pixel_valid[:, 56:].sum() == 0
    assert not patches[:, 0].any()
    assert patches[:, 1:7].all()
    assert not patches[:, 7].any()


def test_patch_valid_mask_requires_more_than_half_content() -> None:
    pixels = torch.zeros(2, 4, dtype=torch.bool)
    pixels[:, :3] = True
    assert patch_valid_mask(pixels, 2).tolist() == [[True, False]]
