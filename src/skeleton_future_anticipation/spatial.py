from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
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


def normalized_xy_to_isotropic(
    coordinates: torch.Tensor,
    image_size: tuple[int, int],
) -> torch.Tensor:
    """Scale normalized x/y coordinates so Euclidean distance matches pixel distance."""

    if coordinates.shape[-1] != 2 or not coordinates.is_floating_point():
        raise ValueError("coordinates must be a floating-point tensor ending in x/y")
    height, width = image_size
    if height < 1 or width < 1:
        raise ValueError("image dimensions must be positive")
    return coordinates * coordinates.new_tensor((width / height, 1.0))


def patch_valid_mask(
    pixel_valid: torch.Tensor,
    patch_size: int,
    *,
    min_content_fraction: float = 0.5,
) -> torch.Tensor:
    """Mark full patches whose valid-pixel fraction exceeds the threshold."""

    if pixel_valid.ndim != 2 or pixel_valid.dtype != torch.bool:
        raise ValueError("pixel_valid must be a two-dimensional boolean mask")
    if patch_size < 1 or not math.isfinite(min_content_fraction):
        raise ValueError("patch size and content threshold are invalid")
    if not 0 <= min_content_fraction <= 1:
        raise ValueError("min_content_fraction must be in [0, 1]")
    grid_height = pixel_valid.shape[0] // patch_size
    grid_width = pixel_valid.shape[1] // patch_size
    if min(grid_height, grid_width) < 1:
        raise ValueError("pixel mask is smaller than one patch")
    cropped = pixel_valid[: grid_height * patch_size, : grid_width * patch_size]
    fractions = (
        cropped.reshape(grid_height, patch_size, grid_width, patch_size)
        .permute(0, 2, 1, 3)
        .float()
        .mean(dim=(-1, -2))
    )
    return fractions > min_content_fraction


@dataclass(frozen=True)
class ExoCameraCalibration:
    camera_name: str
    frame_index: int
    intrinsics: torch.Tensor
    distortion_coeffs: torch.Tensor
    image_size: tuple[int, int]


@lru_cache(maxsize=128)
def _cached_valid_pixel_mask(
    source_image_size: tuple[int, int],
    calibration_image_size: tuple[int, int],
    intrinsics_values: tuple[float, ...],
    distortion_values: tuple[float, ...],
    contract: SpatialFrameContract,
) -> torch.Tensor:
    """Transform source support through the exact rectification and letterbox path."""

    height, width = source_image_size
    source_height, source_width = calibration_image_size
    if min(height, width, source_height, source_width) < 1:
        raise ValueError("source and calibration image dimensions must be positive")
    support = torch.ones(1, 1, height, width, dtype=torch.float32)
    if distortion_values and max(abs(value) for value in distortion_values) > 0:
        try:
            import cv2
            import numpy as np
        except ImportError as error:
            raise RuntimeError(
                "Install opencv-python-headless for formal exo frame undistortion"
            ) from error
        intrinsics = np.asarray(intrinsics_values, dtype=np.float64).reshape(3, 3).copy()
        intrinsics[0] *= width / source_width
        intrinsics[1] *= height / source_height
        intrinsics[2, 2] = 1
        distortion = np.asarray(distortion_values, dtype=np.float64)
        new_intrinsics = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            intrinsics,
            distortion,
            (width, height),
            np.eye(3),
            balance=contract.undistort_balance,
        )
        maps = cv2.fisheye.initUndistortRectifyMap(
            intrinsics,
            distortion,
            np.eye(3),
            new_intrinsics,
            (width, height),
            cv2.CV_32FC1,
        )
        rectified = cv2.remap(
            np.ones((height, width), dtype=np.float32),
            *maps,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        support = torch.from_numpy(rectified)[None, None]

    scale = min(contract.output_height / height, contract.output_width / width)
    resized_height = min(contract.output_height, round(height * scale))
    resized_width = min(contract.output_width, round(width * scale))
    top = (contract.output_height - resized_height) // 2
    left = (contract.output_width - resized_width) // 2
    support = F.interpolate(
        support,
        size=(resized_height, resized_width),
        mode="bilinear",
        align_corners=False,
    )
    canvas = torch.zeros(contract.output_height, contract.output_width)
    canvas[top : top + resized_height, left : left + resized_width] = support[0, 0]
    return canvas > 0.5


def _matrix(value: Any, *, name: str) -> torch.Tensor:
    result = torch.as_tensor(value, dtype=torch.float64)
    if result.shape != (3, 3) or not torch.isfinite(result).all():
        raise ValueError(f"{name} must be a finite 3x3 matrix")
    return result


def resolve_exo_calibration_camera_uid(
    camera_id: str,
    available_calibration_uids: Sequence[str],
) -> str:
    """Resolve a video camera ID to a validated calibration UID."""

    exact = [uid for uid in available_calibration_uids if uid == camera_id]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise ValueError(f"ambiguous calibration camera for {camera_id}")

    suffix = camera_id.removeprefix("cam")
    aliases = [
        uid
        for uid in available_calibration_uids
        if camera_id.startswith("cam")
        and suffix.isdigit()
        and uid.startswith("gp")
        and uid[2:].isdigit()
        and int(uid[2:]) == int(suffix)
    ]
    if len(aliases) == 1:
        return aliases[0]
    if len(aliases) > 1:
        raise ValueError(f"ambiguous calibration camera for {camera_id}")
    raise ValueError(f"calibration is missing for {camera_id}")


@lru_cache(maxsize=64)
def load_exo_camera_calibration(
    path: str | Path,
    frame_id: int,
    camera_name: str,
) -> ExoCameraCalibration:
    """Load the static GoPro calibration accompanying a downloaded exo video."""

    path = Path(path)
    if frame_id < 0 or not camera_name:
        raise ValueError("camera frame and name are invalid")
    if path.suffix.casefold() != ".csv":
        raise ValueError("exo calibration must be a gopro_calibs.csv file")
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    resolved_camera_name = resolve_exo_calibration_camera_uid(
        camera_name,
        [str(item.get("cam_uid", "")) for item in rows],
    )
    row = next(item for item in rows if item.get("cam_uid") == resolved_camera_name)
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
    if min(image_size) < 1:
        raise ValueError("camera image size must be positive")
    return ExoCameraCalibration(
        camera_name=resolved_camera_name,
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

    def _rectification(self, image_size: tuple[int, int]):
        try:
            import cv2
            import numpy as np
        except ImportError as error:
            raise RuntimeError(
                "Install opencv-python-headless for formal exo frame undistortion"
            ) from error
        height, width = image_size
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
        return cv2, np, intrinsics, distortion, new_intrinsics

    def valid_pixel_mask(
        self,
        source_image_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        source_image_size = source_image_size or self.calibration.image_size
        return _cached_valid_pixel_mask(
            source_image_size,
            self.calibration.image_size,
            tuple(float(value) for value in self.calibration.intrinsics.flatten()),
            tuple(float(value) for value in self.calibration.distortion_coeffs),
            self.contract,
        ).clone()

    def transform_distorted_points(self, points: torch.Tensor) -> torch.Tensor:
        """Undistort raw image points, then map them onto the model canvas."""

        return self.transform_source_points(points, self.calibration.image_size)

    def transform_source_points(
        self, points: torch.Tensor, source_image_size: tuple[int, int]
    ) -> torch.Tensor:
        """Map raw points from the actual decoded video resolution to the model canvas."""

        if points.shape[-1] != 2 or not torch.isfinite(points).all():
            raise ValueError("points must contain finite xy coordinates")
        transformed = points.to(torch.float32)
        if self.calibration.distortion_coeffs.numel() and bool(
            self.calibration.distortion_coeffs.abs().max() > 0
        ):
            cv2, np, intrinsics, distortion, new_intrinsics = self._rectification(source_image_size)
            point_array = points.detach().to(torch.float64).cpu().numpy().reshape(-1, 1, 2)
            undistorted = cv2.fisheye.undistortPoints(
                point_array,
                intrinsics,
                distortion,
                R=np.eye(3),
                P=new_intrinsics,
            ).reshape(points.shape)
            transformed = torch.as_tensor(
                undistorted,
                dtype=torch.float32,
                device=points.device,
            )
        scale, top, left, _, _ = self.letterbox_parameters(source_image_size)
        result = transformed * scale
        result = result + result.new_tensor((left, top))
        return result

    def transform_points(self, points: torch.Tensor) -> torch.Tensor:
        """Compatibility alias for raw distorted image points."""

        return self.transform_distorted_points(points)

    def normalize_points(self, points: torch.Tensor) -> torch.Tensor:
        """Normalize raw distorted image points after undistortion."""

        transformed = self.transform_distorted_points(points)
        size = transformed.new_tensor(
            (self.contract.output_width - 1, self.contract.output_height - 1)
        )
        return 2 * transformed / size - 1

    def normalize_source_points(
        self, points: torch.Tensor, source_image_size: tuple[int, int]
    ) -> torch.Tensor:
        """Normalize raw points expressed in the decoded source video's pixel frame."""

        transformed = self.transform_source_points(points, source_image_size)
        size = transformed.new_tensor(
            (self.contract.output_width - 1, self.contract.output_height - 1)
        )
        return 2 * transformed / size - 1

    def transform_boxes(self, boxes: torch.Tensor) -> torch.Tensor:
        if boxes.shape[-1] != 4:
            raise ValueError("boxes must use xyxy coordinates")
        x1, y1, x2, y2 = boxes.unbind(dim=-1)
        corners = torch.stack(
            (
                torch.stack((x1, y1), dim=-1),
                torch.stack((x2, y1), dim=-1),
                torch.stack((x2, y2), dim=-1),
                torch.stack((x1, y2), dim=-1),
            ),
            dim=-2,
        )
        transformed = self.transform_points(corners)
        minimum = transformed.amin(dim=-2)
        maximum = transformed.amax(dim=-2)
        return torch.cat((minimum, maximum), dim=-1)

    def transform_frames(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 4 or frames.shape[1] != 3:
            raise ValueError("frames must have shape [T,3,H,W]")
        rectified = frames
        if self.calibration.distortion_coeffs.numel() and bool(
            self.calibration.distortion_coeffs.abs().max() > 0
        ):
            height, width = frames.shape[-2:]
            cv2, np, intrinsics, distortion, new_intrinsics = self._rectification((height, width))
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
