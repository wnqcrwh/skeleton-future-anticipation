from pathlib import Path

import pytest
import torch

from skeleton_future_anticipation.ego_exo4d import load_egopose_2d, load_take_streams
from skeleton_future_anticipation.spatial import (
    ExoCameraCalibration,
    ExoSpatialTransform,
    SpatialFrameContract,
    load_exo_camera_calibration,
)

FIXTURES = Path(__file__).parent / "fixtures/ego_exo4d"


def test_real_style_frame_indexed_camera_pose_is_parsed() -> None:
    calibration = load_exo_camera_calibration(
        FIXTURES / "real_style_camera_pose.json", 110, "cam02"
    )
    assert calibration.camera_name == "cam02"
    assert calibration.frame_index == 110
    assert calibration.image_size == (2160, 3840)
    assert calibration.intrinsics.shape == (3, 3)

    streams = load_take_streams(FIXTURES / "minimal_take_metadata.json")
    assert streams["take"].exo_calibration == Path(
        "captures/capture/trajectory/gopro_calibs.csv"
    )
    pose = load_egopose_2d(
        FIXTURES / "real_style_body_pose.json",
        FIXTURES / "real_style_camera_pose.json",
        (110 / 30,),
        camera="cam02",
    )
    assert pose.valid[0, 9]
    assert torch.allclose(pose.values[0, 9], torch.tensor([0.0, 0.0, 1.0]))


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
    calibration = load_exo_camera_calibration(
        FIXTURES / "real_style_camera_pose.json", 110, "cam02"
    )
    transform = ExoSpatialTransform(calibration)
    normalized = transform.normalize_points(torch.tensor([1920.0, 1080.0]))
    assert normalized[0] == pytest.approx(2 * 392 / 783 - 1, abs=1e-6)
    assert normalized[1] == pytest.approx(0.0)
    assert SpatialFrameContract.from_mapping(transform.contract.to_dict()) == transform.contract
