from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class SpatialFrameContract:
    frame_space: str = "undistorted_exo"
    output_height: int = 448
    output_width: int = 784
    resize_mode: str = "letterbox"
    preserve_aspect_ratio: bool = True
    coordinate_range: tuple[float, float] = (-1.0, 1.0)
    undistort_balance: float = 0.8

    def __post_init__(self) -> None:
        if self.frame_space != "undistorted_exo":
            raise ValueError("formal spatial frame space must be undistorted_exo")
        if min(self.output_height, self.output_width) < 1:
            raise ValueError("spatial output dimensions must be positive")
        if self.resize_mode != "letterbox" or not self.preserve_aspect_ratio:
            raise ValueError("formal spatial resize must preserve aspect ratio with letterboxing")
        if tuple(self.coordinate_range) != (-1.0, 1.0):
            raise ValueError("model coordinates must use the [-1, 1] range")
        if not math.isfinite(self.undistort_balance) or not 0 <= self.undistort_balance <= 1:
            raise ValueError("undistort_balance must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> SpatialFrameContract:
        payload = dict(values)
        if "coordinate_range" in payload:
            payload["coordinate_range"] = tuple(payload["coordinate_range"])
        return cls(**payload)


DEFAULT_SPATIAL_FRAME_CONTRACT = SpatialFrameContract()


@dataclass(frozen=True)
class ExoCameraCalibration:
    camera_name: str
    frame_index: int
    intrinsics: torch.Tensor
    distortion_coeffs: torch.Tensor
    image_size: tuple[int, int]


def _matrix(value: Any, *, name: str) -> torch.Tensor:
    result = torch.as_tensor(value, dtype=torch.float64)
    if result.shape != (3, 3) or not torch.isfinite(result).all():
        raise ValueError(f"{name} must be a finite 3x3 matrix")
    return result


@lru_cache(maxsize=64)
def load_exo_camera_calibration(
    path: str | Path,
    frame_id: int,
    camera_name: str,
) -> ExoCameraCalibration:
    """Load official static CSV or frame-indexed/static EgoPose JSON calibration."""

    path = Path(path)
    if frame_id < 0 or not camera_name:
        raise ValueError("camera frame and name are invalid")
    if path.suffix.casefold() == ".csv":
        with path.open(newline="", encoding="utf-8") as file:
            row = next((item for item in csv.DictReader(file) if item.get("cam_uid") == camera_name), None)
        if row is None:
            raise ValueError(f"calibration is missing for {camera_name}")
        intrinsics = _matrix(
            [
                [float(row["intrinsics_0"]), 0.0, float(row["intrinsics_2"])],
                [0.0, float(row["intrinsics_1"]), float(row["intrinsics_3"])],
                [0.0, 0.0, 1.0],
            ],
            name="camera intrinsics",
        )
        distortion = torch.tensor(
            [float(row[f"intrinsics_{index}"]) for index in range(4, 8)], dtype=torch.float64
        )
        image_size = (int(row["image_height"]), int(row["image_width"]))
    else:
        with path.open(encoding="utf-8") as file:
            payload = json.load(file)
        if not isinstance(payload, dict):
            raise TypeError("camera pose annotation must contain a top-level object")
        frame_payload = payload.get(str(frame_id), payload)
        camera = frame_payload.get(camera_name) if isinstance(frame_payload, dict) else None
        if not isinstance(camera, dict):
            raise ValueError(f"camera pose is missing frame {frame_id} camera {camera_name}")
        intrinsics = _matrix(camera.get("camera_intrinsics"), name="camera intrinsics")
        distortion = torch.as_tensor(camera.get("distortion_coeffs", ()), dtype=torch.float64)
        if distortion.shape not in {(0,), (4,)} or not torch.isfinite(distortion).all():
            raise ValueError("camera distortion coefficients must contain four finite values")
        size = camera.get("image_size")
        if isinstance(size, (list, tuple)) and len(size) == 2:
            image_size = (int(size[0]), int(size[1]))
        else:
            image_size = (
                round(float(intrinsics[1, 2]) * 2),
                round(float(intrinsics[0, 2]) * 2),
            )
    if min(image_size) < 1:
        raise ValueError("camera image size must be positive")
    return ExoCameraCalibration(
        camera_name=camera_name,
        frame_index=frame_id,
        intrinsics=intrinsics,
        distortion_coeffs=distortion,
        image_size=image_size,
    )


class ExoSpatialTransform:
    """The sole exo RGB/point/box transform into the formal model canvas."""

    def __init__(
        self,
        calibration: ExoCameraCalibration,
        contract: SpatialFrameContract = DEFAULT_SPATIAL_FRAME_CONTRACT,
    ) -> None:
        self.calibration = calibration
        self.contract = contract

    def letterbox_parameters(self, image_size: tuple[int, int]) -> tuple[float, int, int, int, int]:
        height, width = image_size
        if min(height, width) < 1:
            raise ValueError("source image dimensions must be positive")
        scale = min(
            self.contract.output_height / height,
            self.contract.output_width / width,
        )
        resized_height = min(self.contract.output_height, round(height * scale))
        resized_width = min(self.contract.output_width, round(width * scale))
        top = (self.contract.output_height - resized_height) // 2
        left = (self.contract.output_width - resized_width) // 2
        return scale, top, left, resized_height, resized_width

    def transform_points(self, points: torch.Tensor) -> torch.Tensor:
        if points.shape[-1] != 2 or not torch.isfinite(points).all():
            raise ValueError("points must contain finite xy coordinates")
        scale, top, left, _, _ = self.letterbox_parameters(self.calibration.image_size)
        result = points.to(torch.float32) * scale
        result = result + result.new_tensor((left, top))
        return result

    def normalize_points(self, points: torch.Tensor) -> torch.Tensor:
        transformed = self.transform_points(points)
        size = transformed.new_tensor(
            (self.contract.output_width - 1, self.contract.output_height - 1)
        )
        return 2 * transformed / size - 1

    def transform_boxes(self, boxes: torch.Tensor) -> torch.Tensor:
        if boxes.shape[-1] != 4:
            raise ValueError("boxes must use xyxy coordinates")
        corners = boxes.reshape(*boxes.shape[:-1], 2, 2)
        return self.transform_points(corners).reshape_as(boxes)

    def transform_frames(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 4 or frames.shape[1] != 3:
            raise ValueError("frames must have shape [T,3,H,W]")
        rectified = frames
        if self.calibration.distortion_coeffs.numel() and bool(
            self.calibration.distortion_coeffs.abs().max() > 0
        ):
            try:
                import cv2
                import numpy as np
            except ImportError as error:
                raise RuntimeError(
                    "Install opencv-python-headless for formal exo frame undistortion"
                ) from error
            height, width = frames.shape[-2:]
            source_height, source_width = self.calibration.image_size
            intrinsics = self.calibration.intrinsics.numpy().copy()
            intrinsics[0] *= width / source_width
            intrinsics[1] *= height / source_height
            intrinsics[2, 2] = 1
            distortion = self.calibration.distortion_coeffs.numpy()
            new_intrinsics = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                intrinsics,
                distortion,
                (width, height),
                np.eye(3),
                balance=self.contract.undistort_balance,
            )
            maps = cv2.fisheye.initUndistortRectifyMap(
                intrinsics,
                distortion,
                np.eye(3),
                new_intrinsics,
                (width, height),
                cv2.CV_32FC1,
            )
            images = []
            for frame in frames:
                image = frame.permute(1, 2, 0).cpu().numpy()
                image = cv2.remap(image, *maps, interpolation=cv2.INTER_LINEAR)
                images.append(torch.from_numpy(image).permute(2, 0, 1))
            rectified = torch.stack(images).to(device=frames.device, dtype=frames.dtype)
        _, top, left, resized_height, resized_width = self.letterbox_parameters(
            tuple(rectified.shape[-2:])
        )
        resized = F.interpolate(
            rectified,
            size=(resized_height, resized_width),
            mode="bilinear",
            align_corners=False,
        )
        canvas = resized.new_zeros(
            resized.shape[0], 3, self.contract.output_height, self.contract.output_width
        )
        canvas[..., top : top + resized_height, left : left + resized_width] = resized
        return canvas
