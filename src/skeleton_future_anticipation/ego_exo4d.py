from __future__ import annotations

import csv
import hashlib
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from .spatial import (
    DEFAULT_SPATIAL_FRAME_CONTRACT,
    ExoSpatialTransform,
    SpatialFrameContract,
    load_exo_camera_calibration,
    patch_valid_mask,
)
from .temporal import scout_frame_indices


@dataclass(frozen=True)
class KeystepSegment:
    take_uid: str
    take_name: str
    scenario: str
    start_time: float
    end_time: float
    step_unique_id: int
    label_id: int | None
    step_name: str
    ego_view: str | None = None
    exo_views: tuple[str, ...] = ()

    @property
    def target_id(self) -> int:
        if self.label_id is None:
            raise ValueError("label_id is missing; apply the experiment label mapping")
        return self.label_id


@dataclass(frozen=True)
class AnticipationWindow:
    segment: KeystepSegment
    horizon: float
    observation_start: float
    observation_end: float


REQUIRED_HORIZONS = (0.5, 1.0, 2.0, 4.0)
FUTURE_POSE_TRANSITION_STEPS = 15
FUTURE_POSE_PRE_ACTION_SECONDS = 0.5
FUTURE_POSE_POST_ACTION_SECONDS = 1.0


@dataclass(frozen=True)
class CorePreflightContract:
    """Canonical, serializable definition of the frozen sample universe."""

    required_horizons: tuple[float, ...]
    observation_frames: int
    model_fps: float
    source_pose_fps: float
    min_observation_frame_coverage: float
    min_observation_joint_coverage: float
    min_root_coverage: float
    min_median_confidence: float
    min_active_hand_coverage: float
    max_missing_frame_gap: int
    min_usable_annotation_count: int

    def __post_init__(self) -> None:
        if tuple(self.required_horizons) != REQUIRED_HORIZONS:
            raise ValueError(f"required_horizons must be exactly {REQUIRED_HORIZONS}")
        if self.observation_frames < 1:
            raise ValueError("observation_frames must be positive")
        if self.model_fps <= 0 or self.source_pose_fps <= 0:
            raise ValueError("model_fps and source_pose_fps must be positive")
        for name, value in (
            ("min_observation_frame_coverage", self.min_observation_frame_coverage),
            ("min_observation_joint_coverage", self.min_observation_joint_coverage),
            ("min_root_coverage", self.min_root_coverage),
            ("min_median_confidence", self.min_median_confidence),
            ("min_active_hand_coverage", self.min_active_hand_coverage),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0,1]")
        if self.min_usable_annotation_count < 1:
            raise ValueError("min_usable_annotation_count must be positive")
        if self.max_missing_frame_gap < 0:
            raise ValueError("max_missing_frame_gap must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "required_horizons": list(self.required_horizons),
            "observation_frames": self.observation_frames,
            "model_fps": self.model_fps,
            "source_pose_fps": self.source_pose_fps,
            "min_observation_frame_coverage": self.min_observation_frame_coverage,
            "min_observation_joint_coverage": self.min_observation_joint_coverage,
            "min_root_coverage": self.min_root_coverage,
            "min_median_confidence": self.min_median_confidence,
            "min_active_hand_coverage": self.min_active_hand_coverage,
            "max_missing_frame_gap": self.max_missing_frame_gap,
            "min_usable_annotation_count": self.min_usable_annotation_count,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> CorePreflightContract:
        required = {
            "required_horizons",
            "observation_frames",
            "model_fps",
            "source_pose_fps",
            "min_observation_frame_coverage",
            "min_observation_joint_coverage",
            "min_root_coverage",
            "min_median_confidence",
            "min_active_hand_coverage",
            "max_missing_frame_gap",
            "min_usable_annotation_count",
        }
        missing = required - value.keys()
        if missing:
            raise ValueError(f"preflight contract is missing fields: {sorted(missing)}")
        return cls(
            required_horizons=tuple(float(item) for item in value["required_horizons"]),
            observation_frames=int(value["observation_frames"]),
            model_fps=float(value["model_fps"]),
            source_pose_fps=float(value["source_pose_fps"]),
            min_observation_frame_coverage=float(value["min_observation_frame_coverage"]),
            min_observation_joint_coverage=float(value["min_observation_joint_coverage"]),
            min_root_coverage=float(value["min_root_coverage"]),
            min_median_confidence=float(value["min_median_confidence"]),
            min_active_hand_coverage=float(value["min_active_hand_coverage"]),
            max_missing_frame_gap=int(value["max_missing_frame_gap"]),
            min_usable_annotation_count=int(value["min_usable_annotation_count"]),
        )


@dataclass(frozen=True)
class UsableAnnotationEntry:
    annotation_key: str
    take_uid: str
    step_unique_id: int
    label_id: int
    tracked_pose_path: str | None = None
    pose_track_key: str | None = None
    tracked_pose_sha256: str | None = None

    def to_dict(self) -> dict[str, str | int | None]:
        return {
            "annotation_key": self.annotation_key,
            "take_uid": self.take_uid,
            "step_unique_id": self.step_unique_id,
            "label_id": self.label_id,
            "tracked_pose_path": self.tracked_pose_path,
            "pose_track_key": self.pose_track_key,
            "tracked_pose_sha256": self.tracked_pose_sha256,
        }


def annotation_key(segment: KeystepSegment) -> str:
    """Stable identity for one keystep annotation across all horizons."""

    return (
        f"{segment.take_uid}|{segment.step_unique_id}|"
        f"{segment.start_time:.6f}|{segment.end_time:.6f}"
    )


@dataclass(frozen=True)
class AnticipationAnnotationGroup:
    segment: KeystepSegment
    windows: tuple[AnticipationWindow, ...]

    def __post_init__(self) -> None:
        horizons = tuple(window.horizon for window in self.windows)
        if len(self.windows) != len(REQUIRED_HORIZONS) or horizons != REQUIRED_HORIZONS:
            raise ValueError(
                f"annotation groups require horizons in fixed order {REQUIRED_HORIZONS}"
            )
        if any(
            annotation_key(window.segment) != annotation_key(self.segment)
            for window in self.windows
        ):
            raise ValueError("every grouped window must belong to the same annotation")


@dataclass(frozen=True)
class TakeStreams:
    take_uid: str
    take_name: str
    best_exo_camera: str
    ego_camera: str
    exo_video: Path
    ego_video: Path
    exo_calibration: Path | None = None
    ego_videos: Mapping[str, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class SampledPose:
    values: torch.Tensor
    valid: torch.Tensor
    source_frames: tuple[int | None, ...]


@dataclass(frozen=True)
class EgoExo4DSample:
    """Paths and causal time ranges needed to materialize one training sample."""

    window: AnticipationWindow
    label_id: int
    exo_video: Path
    exo_camera: str
    exo_calibration: Path | None = None
    tracked_pose: Path | None = None
    pose_track_key: str | None = None
    tracked_pose_sha256: str | None = None


@dataclass(frozen=True)
class EgoExo4DAnnotationSample:
    """One sampler item containing all four horizons of one annotation."""

    group: AnticipationAnnotationGroup
    horizons: tuple[EgoExo4DSample, ...]

    def __post_init__(self) -> None:
        if tuple(sample.window.horizon for sample in self.horizons) != REQUIRED_HORIZONS:
            raise ValueError("annotation samples require exactly the four fixed horizons")
        if any(
            annotation_key(sample.window.segment) != annotation_key(self.group.segment)
            for sample in self.horizons
        ):
            raise ValueError("annotation sample horizons do not share one annotation")

    @property
    def label_id(self) -> int:
        return self.group.segment.target_id


PROTOTYPE_FORMAT_VERSION = 2
INTERACTION_TARGET_FORMAT_VERSION = 4
USABLE_ANNOTATION_MANIFEST_FORMAT_VERSION = 5


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def calibration_manifest_sha256(
    samples: Sequence[EgoExo4DAnnotationSample],
) -> str:
    """Hash the exact calibration bytes and resolved exo camera used by each take."""

    by_take: dict[str, tuple[Path, str]] = {}
    for item in samples:
        if not item.horizons:
            continue
        sample = item.horizons[0]
        if sample.exo_calibration is None or not sample.exo_calibration.is_file():
            raise ValueError(f"calibration is unavailable for take {item.group.segment.take_uid}")
        resolved_camera = load_exo_camera_calibration(
            sample.exo_calibration,
            0,
            sample.exo_camera,
        ).camera_name
        dependency = (sample.exo_calibration, resolved_camera)
        take_uid = item.group.segment.take_uid
        if take_uid in by_take and by_take[take_uid] != dependency:
            raise ValueError(f"take {take_uid} has inconsistent calibration dependencies")
        by_take[take_uid] = dependency
    manifest = [
        {
            "take_uid": take_uid,
            "calibration_file_sha256": file_sha256(path),
            "camera_uid": camera_uid,
        }
        for take_uid, (path, camera_uid) in sorted(by_take.items())
    ]
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def load_usable_annotation_manifest(
    path: str | Path,
    *,
    expected_split: str | None = None,
    expected_mapping_sha256: str | None = None,
    expected_annotations_sha256: str | None = None,
    expected_takes_sha256: str | None = None,
    expected_calibration_manifest_sha256: str | None = None,
    expected_contract: CorePreflightContract | None = None,
    expected_spatial_contract: SpatialFrameContract | None = None,
) -> tuple[dict[str, Any], tuple[UsableAnnotationEntry, ...]]:
    """Load a frozen annotation manifest and reject provenance drift."""

    with Path(path).open(encoding="utf-8") as file:
        artifact = json.load(file)
    if not isinstance(artifact, dict) or set(artifact) != {"metadata", "entries"}:
        raise ValueError("usable annotation manifest must contain metadata and entries")
    metadata = artifact["metadata"]
    raw_entries = artifact["entries"]
    required_metadata = {
        "format_version",
        "stage",
        "split",
        "mapping_sha256",
        "annotations_sha256",
        "takes_sha256",
        "calibration_manifest_sha256",
        "preflight_contract",
        "spatial_frame_contract",
        "num_annotations",
    }
    if not isinstance(metadata, dict) or not required_metadata <= metadata.keys():
        raise ValueError("usable annotation manifest metadata is incomplete")
    if metadata["format_version"] != USABLE_ANNOTATION_MANIFEST_FORMAT_VERSION:
        raise ValueError("unsupported usable annotation manifest format")
    if metadata["stage"] != "fixed_usable_annotation_manifest":
        raise ValueError("usable annotation manifest has the wrong artifact stage")
    checks = (
        ("split", expected_split),
        ("mapping_sha256", expected_mapping_sha256),
        ("annotations_sha256", expected_annotations_sha256),
        ("takes_sha256", expected_takes_sha256),
        ("calibration_manifest_sha256", expected_calibration_manifest_sha256),
    )
    for name, expected in checks:
        if expected is not None and metadata[name] != expected:
            raise ValueError(f"usable annotation manifest {name} does not match current inputs")
    contract = CorePreflightContract.from_mapping(metadata["preflight_contract"])
    if expected_contract is not None and contract != expected_contract:
        raise ValueError("usable annotation manifest preflight contract does not match")
    spatial_contract = SpatialFrameContract.from_mapping(metadata["spatial_frame_contract"])
    if expected_spatial_contract is not None and spatial_contract != expected_spatial_contract:
        raise ValueError("usable annotation manifest spatial frame contract does not match")
    if not isinstance(raw_entries, list):
        raise TypeError("usable annotation manifest entries must be a list")
    entries: list[UsableAnnotationEntry] = []
    seen: set[str] = set()
    external_entry = {"annotation_key", "take_uid", "step_unique_id", "label_id"} | {
        "tracked_pose_path",
        "pose_track_key",
        "tracked_pose_sha256",
    }
    for raw in raw_entries:
        if not isinstance(raw, dict) or set(raw) != external_entry:
            raise ValueError("usable annotation manifest entry fields are invalid")
        tracked_values = (
            raw.get("tracked_pose_path"),
            raw.get("pose_track_key"),
            raw.get("tracked_pose_sha256"),
        )
        if any(value is None for value in tracked_values):
            raise ValueError("WholeBody133 manifest provenance is required")
        tracked_path = Path(str(tracked_values[0]))
        digest = str(tracked_values[2])
        if (
            tracked_path.is_absolute()
            or ".." in tracked_path.parts
            or not str(tracked_values[1])
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest.lower())
        ):
            raise ValueError("external pose manifest provenance is invalid")
        entry = UsableAnnotationEntry(
            annotation_key=str(raw["annotation_key"]),
            take_uid=str(raw["take_uid"]),
            step_unique_id=int(raw["step_unique_id"]),
            label_id=int(raw["label_id"]),
            tracked_pose_path=str(tracked_values[0]),
            pose_track_key=str(tracked_values[1]),
            tracked_pose_sha256=str(tracked_values[2]).lower(),
        )
        if entry.annotation_key in seen:
            raise ValueError("usable annotation manifest contains duplicate annotation keys")
        seen.add(entry.annotation_key)
        entries.append(entry)
    if metadata["num_annotations"] != len(entries):
        raise ValueError("usable annotation manifest count does not match its entries")
    return metadata, tuple(entries)


def timestamp_to_frame(timestamp: float, fps: float) -> int:
    """Map seconds to the nearest frame with deterministic half-up rounding."""

    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError("timestamp must be finite and non-negative")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    return math.floor(timestamp * fps + 0.5 + 1e-9)


def load_take_streams(path: str | Path, *, downscaled: str = "448") -> dict[str, TakeStreams]:
    """Resolve synchronized best-exo and Aria RGB paths from takes.json."""

    with Path(path).open(encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, list):
        raise TypeError("takes metadata must contain a top-level list")

    result: dict[str, TakeStreams] = {}
    for take in payload:
        if not isinstance(take, dict) or take.get("is_dropped"):
            continue
        videos = take.get("frame_aligned_videos")
        best_exo = take.get("best_exo")
        if not isinstance(videos, dict) or not isinstance(best_exo, str):
            continue
        exo_streams = videos.get(best_exo)
        if not isinstance(exo_streams, dict) or not exo_streams:
            continue
        exo = next(iter(exo_streams.values()))
        ego_candidates = [
            (camera, streams["rgb"])
            for camera, streams in videos.items()
            if isinstance(streams, dict) and isinstance(streams.get("rgb"), dict)
        ]
        if not isinstance(exo, dict) or not ego_candidates:
            continue
        ego_camera, ego = min(ego_candidates, key=lambda item: item[0])
        exo_relative = exo.get("relative_path")
        ego_relative = ego.get("relative_path")
        if not isinstance(exo_relative, str) or not isinstance(ego_relative, str):
            continue
        take_root = Path(str(take["root_dir"]))
        base = take_root
        if downscaled:
            base = base / "frame_aligned_videos" / "downscaled" / downscaled
            exo_relative = Path(exo_relative).name
            ego_relative = Path(ego_relative).name
        ego_videos = {
            camera: base
            / (
                Path(str(candidate["relative_path"])).name
                if downscaled
                else candidate["relative_path"]
            )
            for camera, candidate in ego_candidates
            if isinstance(candidate.get("relative_path"), str)
        }
        result[str(take["take_uid"])] = TakeStreams(
            take_uid=str(take["take_uid"]),
            take_name=str(take["take_name"]),
            best_exo_camera=best_exo,
            ego_camera=ego_camera,
            exo_video=base / exo_relative,
            ego_video=base / ego_relative,
            exo_calibration=take_root / "trajectory/gopro_calibs.csv",
            ego_videos=ego_videos,
        )
    return result


def resolve_annotation_ego_stream(
    ego_segment_name: str | None,
    ego_videos: Mapping[str, Path],
) -> tuple[str, Path] | None:
    """Resolve an official benchmark clip name to one verified Aria stream."""

    if ego_segment_name is None:
        return next(iter(ego_videos.items())) if len(ego_videos) == 1 else None
    segment_name = Path(ego_segment_name).name
    matches = [
        (camera_id, video_path)
        for camera_id, video_path in ego_videos.items()
        if segment_name.endswith(Path(video_path).name)
    ]
    return matches[0] if len(matches) == 1 else None


def build_sample_manifest(
    windows: Iterable[AnticipationWindow],
    streams: Mapping[str, TakeStreams],
    *,
    data_root: str | Path,
) -> list[EgoExo4DSample]:
    """Join keysteps and exo streams; pose provenance is attached separately."""

    data_root = Path(data_root)

    def materialize(path: Path) -> Path:
        return path if path.is_absolute() else data_root / path

    samples: list[EgoExo4DSample] = []
    for window in windows:
        stream = streams.get(window.segment.take_uid)
        if stream is None:
            continue
        if window.segment.label_id is None:
            raise ValueError(
                "sample has no label_id; pass the experiment step_unique_id-to-label_id "
                "mapping when loading keystep segments"
            )
        samples.append(
            EgoExo4DSample(
                window=window,
                label_id=window.segment.label_id,
                exo_video=materialize(stream.exo_video),
                exo_camera=stream.best_exo_camera,
                exo_calibration=(
                    materialize(stream.exo_calibration)
                    if stream.exo_calibration is not None
                    else None
                ),
            )
        )
    return samples


def load_label_mapping(path: str | Path) -> dict[int, int]:
    """Read a step_unique_id -> contiguous experiment label_id mapping."""

    mapping: dict[int, int] = {}
    label_ids: set[int] = set()
    with Path(path).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if "step_unique_id" not in row or "label_id" not in row:
                raise ValueError("label mapping must contain step_unique_id and label_id")
            step_id = int(row["step_unique_id"])
            label_id = int(row["label_id"])
            if step_id in mapping or label_id in label_ids:
                raise ValueError("label mapping contains duplicate ids")
            mapping[step_id] = label_id
            label_ids.add(label_id)
    if not mapping or label_ids != set(range(len(label_ids))):
        raise ValueError("label_id values must be contiguous and start at zero")
    return mapping


def load_label_descriptions(path: str | Path) -> dict[int, tuple[str, ...]]:
    """Group action descriptions by experiment label id."""

    descriptions: dict[int, list[str]] = {}
    with Path(path).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if not {"label_id", "step_name"} <= row.keys():
                raise ValueError("label mapping must contain label_id and step_name")
            label_id = int(row["label_id"])
            name = row["step_name"].strip()
            if not name:
                raise ValueError("every mapped action needs a non-empty step_name")
            names = descriptions.setdefault(label_id, [])
            if name not in names:
                names.append(name)
    if set(descriptions) != set(range(len(descriptions))):
        raise ValueError("description label_id values must be contiguous and start at zero")
    return {label_id: tuple(names) for label_id, names in descriptions.items()}


def build_action_text_prototypes(
    descriptions: Mapping[int, Sequence[str]],
    encode_text: Callable[[Sequence[str]], torch.Tensor],
    *,
    prompt_template: str = "a person will {action}",
) -> torch.Tensor:
    """Encode each description once and average it into one fixed prototype per class."""

    if set(descriptions) != set(range(len(descriptions))):
        raise ValueError("description ids must be contiguous and start at zero")
    prompts: list[str] = []
    class_ids: list[int] = []
    for label_id in range(len(descriptions)):
        names = descriptions[label_id]
        if not names:
            raise ValueError("every class needs at least one description")
        for name in names:
            prompts.append(prompt_template.format(action=name.strip()))
            class_ids.append(label_id)
    embeddings = encode_text(prompts)
    if (
        not isinstance(embeddings, torch.Tensor)
        or embeddings.ndim != 2
        or embeddings.shape[0] != len(prompts)
        or not embeddings.is_floating_point()
        or not torch.isfinite(embeddings).all()
    ):
        raise ValueError("text encoder must return finite floating embeddings [N, E]")
    embeddings = F.normalize(embeddings, dim=-1)
    prototypes = torch.zeros(
        len(descriptions), embeddings.shape[1], device=embeddings.device, dtype=embeddings.dtype
    )
    prototypes.index_add_(0, torch.tensor(class_ids, device=embeddings.device), embeddings)
    if (prototypes.norm(dim=-1) <= 1e-8).any():
        raise ValueError("averaged action text prototypes must not be zero")
    return F.normalize(prototypes, dim=-1)


def load_action_text_prototypes(
    path: str | Path, *, num_classes: int, semantic_dim: int
) -> torch.Tensor:
    """Load and validate the fixed prototype artifact used by the model and Dataset."""

    artifact = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(artifact, dict) or set(artifact) != {"prototypes", "metadata"}:
        raise ValueError("legacy prototype tensors are unsupported; regenerate the artifact")
    metadata = artifact["metadata"]
    required_metadata = {
        "format_version",
        "model",
        "revision",
        "pooling",
        "prompt_template",
        "num_classes",
        "semantic_dim",
        "mapping_sha256",
    }
    if not isinstance(metadata, dict) or not required_metadata <= metadata.keys():
        raise ValueError("prototype artifact metadata is incomplete")
    if (
        metadata["format_version"] != PROTOTYPE_FORMAT_VERSION
        or metadata["num_classes"] != num_classes
        or metadata["semantic_dim"] != semantic_dim
        or any(
            not isinstance(metadata[name], str) or not metadata[name]
            for name in ("model", "revision", "pooling", "prompt_template", "mapping_sha256")
        )
    ):
        raise ValueError("prototype artifact metadata does not match the model contract")
    prototypes = artifact["prototypes"]
    if not isinstance(prototypes, torch.Tensor) or prototypes.shape != (
        num_classes,
        semantic_dim,
    ):
        raise ValueError("action text prototype shape does not match model configuration")
    if (
        not prototypes.is_floating_point()
        or not torch.isfinite(prototypes).all()
        or (prototypes.norm(dim=-1) <= 1e-8).any()
    ):
        raise ValueError("action text prototypes must be finite non-zero floating vectors")
    return F.normalize(prototypes, dim=-1)


def load_prototype_metadata(path: str | Path) -> dict[str, Any]:
    artifact = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(artifact, dict) or not isinstance(artifact.get("metadata"), dict):
        raise TypeError("prototype artifact metadata is missing")
    return dict(artifact["metadata"])


def load_interaction_target_artifact(
    path: str | Path,
) -> tuple[dict[str, Mapping[str, Any]], dict[str, Any]]:
    artifact = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(artifact, dict) or set(artifact) != {
        "format_version",
        "metadata",
        "targets",
    }:
        raise ValueError("legacy interaction targets are unsupported; regenerate the artifact")
    if artifact["format_version"] != INTERACTION_TARGET_FORMAT_VERSION:
        raise ValueError("interaction-target format version is unsupported")
    metadata = artifact["metadata"]
    targets = artifact["targets"]
    required_metadata = {
        "detector_model",
        "detector_revision",
        "box_threshold",
        "text_threshold",
        "min_confidence",
        "min_stability_iou",
        "resize_scale",
        "brightness_scale",
        "mapping_sha256",
        "prompts_sha256",
        "annotations_sha256",
        "takes_sha256",
        "calibration_manifest_sha256",
        "observation_frames",
        "model_fps",
        "scout_frames",
        "patch_size",
        "horizons",
        "spatial_frame_contract",
    }
    if not isinstance(metadata, dict) or not required_metadata <= metadata.keys():
        raise ValueError("interaction-target metadata is incomplete")
    SpatialFrameContract.from_mapping(metadata["spatial_frame_contract"])
    for name in (
        "detector_model",
        "detector_revision",
        "mapping_sha256",
        "prompts_sha256",
        "annotations_sha256",
        "takes_sha256",
        "calibration_manifest_sha256",
    ):
        if not isinstance(metadata[name], str) or not metadata[name]:
            raise ValueError(f"interaction-target metadata {name} must be a non-empty string")
    for name in (
        "mapping_sha256",
        "prompts_sha256",
        "annotations_sha256",
        "takes_sha256",
        "calibration_manifest_sha256",
    ):
        try:
            valid_hash = len(metadata[name]) == 64 and int(metadata[name], 16) >= 0
        except ValueError:
            valid_hash = False
        if not valid_hash:
            raise ValueError(f"interaction-target metadata {name} is not a SHA-256 digest")
    for name in ("box_threshold", "text_threshold", "min_confidence", "min_stability_iou"):
        value = metadata[name]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"interaction-target metadata {name} must be in [0, 1]")
    for name in ("resize_scale", "brightness_scale"):
        value = metadata[name]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value < 1:
            raise ValueError(f"interaction-target metadata {name} must be in (0, 1)")
    if (
        any(
            not isinstance(metadata[name], int) or metadata[name] < 1
            for name in ("observation_frames", "scout_frames", "patch_size")
        )
        or not isinstance(metadata["model_fps"], (int, float))
        or not math.isfinite(metadata["model_fps"])
        or metadata["model_fps"] <= 0
    ):
        raise ValueError("interaction-target timing and grid metadata are invalid")
    horizons = metadata["horizons"]
    if (
        not isinstance(horizons, (list, tuple))
        or not horizons
        or any(
            not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0
            for value in horizons
        )
    ):
        raise ValueError("interaction-target horizons must be finite and positive")
    if not isinstance(targets, dict):
        raise TypeError("interaction-target artifact targets must be a dictionary")
    required_target = {
        "mask",
        "valid",
        "confidence",
        "image_size",
        "grid_size",
        "sample_key",
        "scout_timestamps",
        "prompts",
        "source",
        "detector_model",
        "detector_revision",
        "min_stability_iou",
        "min_confidence",
    }
    for key, target in targets.items():
        if not isinstance(key, str) or not isinstance(target, Mapping):
            raise TypeError("interaction-target entries must map string keys to dictionaries")
        if not required_target <= target.keys() or target["sample_key"] != key:
            raise ValueError(f"interaction-target entry is incomplete or mis-keyed: {key}")
        mask = target["mask"]
        valid = target["valid"]
        confidence = target["confidence"]
        image_size = target["image_size"]
        grid_size = target["grid_size"]
        timestamps = target["scout_timestamps"]
        if (
            not isinstance(mask, torch.Tensor)
            or mask.ndim != 3
            or mask.shape[0] != metadata["scout_frames"]
            or not mask.is_floating_point()
            or not torch.isfinite(mask).all()
            or ((mask < 0) | (mask > 1)).any()
        ):
            raise ValueError(f"interaction-target mask is invalid: {key}")
        if (
            not isinstance(valid, torch.Tensor)
            or valid.shape != mask.shape[:1]
            or valid.dtype != torch.bool
            or not isinstance(confidence, torch.Tensor)
            or confidence.shape != mask.shape[:1]
            or not confidence.is_floating_point()
            or not torch.isfinite(confidence).all()
            or ((confidence < 0) | (confidence > 1)).any()
        ):
            raise ValueError(f"interaction-target validity/confidence is invalid: {key}")
        mask_confidence = mask.flatten(1).amax(dim=-1)
        if not torch.equal(valid, mask_confidence > 0) or not torch.allclose(
            confidence.to(mask_confidence.dtype), mask_confidence, atol=1e-6, rtol=0
        ):
            raise ValueError(f"interaction-target mask and confidence disagree: {key}")
        if (
            not isinstance(image_size, torch.Tensor)
            or image_size.shape != (2,)
            or image_size.dtype != torch.long
            or not isinstance(grid_size, torch.Tensor)
            or grid_size.shape != (2,)
            or grid_size.dtype != torch.long
            or tuple(grid_size.tolist()) != mask.shape[1:]
            or not torch.equal(image_size // metadata["patch_size"], grid_size)
        ):
            raise ValueError(f"interaction-target image and grid size disagree: {key}")
        if (
            not isinstance(timestamps, torch.Tensor)
            or timestamps.shape != mask.shape[:1]
            or not timestamps.is_floating_point()
            or not torch.isfinite(timestamps).all()
            or (timestamps < 0).any()
        ):
            raise ValueError(f"interaction-target timestamps are invalid: {key}")
        prompts = target["prompts"]
        if not isinstance(prompts, (list, tuple)) or any(
            not isinstance(prompt, str) or not prompt for prompt in prompts
        ):
            raise ValueError(f"interaction-target prompts are invalid: {key}")
        if (
            target["detector_model"] != metadata["detector_model"]
            or target["detector_revision"] != metadata["detector_revision"]
            or target["min_stability_iou"] != metadata["min_stability_iou"]
            or target["min_confidence"] != metadata["min_confidence"]
            or not isinstance(target["source"], str)
            or not target["source"]
        ):
            raise ValueError(f"interaction-target source metadata disagrees: {key}")
    return dict(targets), dict(metadata)


def _segment_from_row(
    row: dict,
    *,
    take: dict | None = None,
    label_mapping: Mapping[int, int] | None = None,
) -> KeystepSegment:
    take = take or row
    paths = tuple(row.get("segment_name_list", ()))
    ego_view = row.get("ego_segment_name")
    exo_views = tuple(path for path in paths if path != ego_view and "aria" not in path.lower())
    step_unique_id = int(row["step_unique_id"])
    if label_mapping is not None:
        label_id = label_mapping.get(step_unique_id)
    else:
        raw_label = row.get("label_id")
        label_id = int(raw_label) if raw_label is not None else None
    segment = KeystepSegment(
        take_uid=str(row.get("take_uid", take.get("take_uid", ""))),
        take_name=str(row.get("take_name", take.get("take_name", ""))),
        scenario=str(row.get("scenario_name", take.get("scenario", "unknown"))),
        start_time=float(row["start_time"]),
        end_time=float(row["end_time"]),
        step_unique_id=step_unique_id,
        label_id=label_id,
        step_name=str(row["step_name"]),
        ego_view=ego_view,
        exo_views=exo_views,
    )
    if not segment.take_uid or not segment.take_name:
        raise ValueError("keystep segment is missing take_uid or take_name")
    if segment.start_time < 0 or segment.end_time <= segment.start_time:
        times = (segment.start_time, segment.end_time)
        raise ValueError(f"invalid times for {segment.take_name}: {times}")
    return segment


def load_keystep_segments(
    path: str | Path,
    *,
    label_mapping: Mapping[int, int] | None = None,
    skip_invalid: bool = False,
) -> list[KeystepSegment]:
    """Read either official benchmark segments or raw keystep annotations."""

    with Path(path).open(encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise TypeError("keystep annotations must contain a top-level object")

    rows: list[tuple[dict, dict | None]]
    if isinstance(payload.get("segments"), list):
        rows = [(row, None) for row in payload["segments"]]
    else:
        annotations = payload.get("annotations")
        if not isinstance(annotations, dict):
            raise TypeError("expected top-level 'segments' list or 'annotations' object")
        rows = [(row, take) for take in annotations.values() for row in take.get("segments", ())]

    segments: list[KeystepSegment] = []
    for row, take in rows:
        try:
            if label_mapping is not None and int(row["step_unique_id"]) not in label_mapping:
                continue
            segments.append(_segment_from_row(row, take=take, label_mapping=label_mapping))
        except (KeyError, TypeError, ValueError):
            if not skip_invalid:
                raise
    return segments


def build_anticipation_windows(
    segments: Iterable[KeystepSegment],
    *,
    observation_seconds: float,
    horizons: tuple[float, ...],
) -> list[AnticipationWindow]:
    """Cut past-only exo windows ending h seconds before each selected keystep."""

    numeric_options = (observation_seconds, *horizons)
    if not all(math.isfinite(value) for value in numeric_options):
        raise ValueError("window durations and horizons must be finite")
    if observation_seconds <= 0:
        raise ValueError("observation_seconds must be positive")
    if not horizons or any(horizon <= 0 for horizon in horizons):
        raise ValueError("horizons must be positive")

    windows: list[AnticipationWindow] = []
    for segment in segments:
        for horizon in horizons:
            observation_end = segment.start_time - horizon
            observation_start = observation_end - observation_seconds
            if observation_start < 0:
                continue
            windows.append(
                AnticipationWindow(
                    segment=segment,
                    horizon=horizon,
                    observation_start=observation_start,
                    observation_end=observation_end,
                )
            )
    return windows


def build_annotation_groups(
    windows: Iterable[AnticipationWindow],
    *,
    required_horizons: tuple[float, ...] = REQUIRED_HORIZONS,
) -> list[AnticipationAnnotationGroup]:
    """Group complete horizons without mistaking a missing window for a passing one."""

    if tuple(sorted(required_horizons)) != REQUIRED_HORIZONS:
        raise ValueError(f"required_horizons must be exactly {REQUIRED_HORIZONS}")
    grouped: dict[str, list[AnticipationWindow]] = {}
    segments: dict[str, KeystepSegment] = {}
    for window in windows:
        key = annotation_key(window.segment)
        grouped.setdefault(key, []).append(window)
        segments[key] = window.segment

    result: list[AnticipationAnnotationGroup] = []
    for key in sorted(grouped):
        ordered = tuple(sorted(grouped[key], key=lambda window: window.horizon))
        horizons = tuple(window.horizon for window in ordered)
        if len(ordered) != len(REQUIRED_HORIZONS) or horizons != REQUIRED_HORIZONS:
            continue
        result.append(AnticipationAnnotationGroup(segments[key], ordered))
    return result


def build_annotation_sample_manifest(
    groups: Iterable[AnticipationAnnotationGroup],
    streams: Mapping[str, TakeStreams],
    *,
    data_root: str | Path,
) -> list[EgoExo4DAnnotationSample]:
    """Join only complete annotation groups to their four materializable samples."""

    result: list[EgoExo4DAnnotationSample] = []
    for group in groups:
        samples = build_sample_manifest(
            group.windows,
            streams,
            data_root=data_root,
        )
        if len(samples) != len(REQUIRED_HORIZONS):
            continue
        result.append(EgoExo4DAnnotationSample(group, tuple(samples)))
    return result


def build_observation_timestamps(
    window: AnticipationWindow, *, num_frames: int, fps: float
) -> tuple[float, ...]:
    """Build the fixed causal RGB/pose axis shared by Dataset and pseudo labels."""

    if num_frames < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("observation frame count and fps must be positive")
    timestamps = tuple(
        window.observation_end - (num_frames - frame) / fps for frame in range(num_frames)
    )
    if timestamps[0] < window.observation_start - 1e-6:
        raise ValueError("observation frames and fps exceed the causal window")
    return timestamps


def build_future_pose_timestamps(
    action_start: float,
    action_end: float,
    *,
    transition_steps: int = FUTURE_POSE_TRANSITION_STEPS,
    pre_action_seconds: float = FUTURE_POSE_PRE_ACTION_SECONDS,
    post_action_seconds: float = FUTURE_POSE_POST_ACTION_SECONDS,
) -> tuple[float, ...]:
    """Build the shared privileged-teacher axis without changing causal inputs."""

    values = (action_start, action_end, pre_action_seconds, post_action_seconds)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("future-pose timing values must be finite")
    if action_start < 0 or action_end <= action_start:
        raise ValueError("future-pose action times are invalid")
    if transition_steps < 2 or min(pre_action_seconds, post_action_seconds) < 0:
        raise ValueError("future-pose transition geometry is invalid")
    first = max(0.0, action_start - pre_action_seconds)
    last = action_start + post_action_seconds
    if last <= first:
        raise ValueError("future-pose teacher interval is empty")
    stride = (last - first) / (transition_steps - 1)
    return tuple(first + index * stride for index in range(transition_steps))


def summarize_future_pose_coverage(
    samples: Sequence[EgoExo4DAnnotationSample | EgoExo4DSample],
    *,
    future_pose_dir: str | Path,
    source_pose_fps: float = 15.0,
    min_pose_confidence: float = 0.2,
    transition_steps: int = FUTURE_POSE_TRANSITION_STEPS,
) -> dict[str, Any]:
    """Summarize exact-frame teacher coverage without decoding future RGB.

    Joint coverage applies the same body-geometry rejection as the Dataset, then
    measures routing-joint confidence before spatial and observed-support masks.
    """

    if not samples:
        raise ValueError("future-pose coverage requires at least one sample")
    future_pose_dir = Path(future_pose_dir)
    if not future_pose_dir.is_dir():
        raise ValueError("future_pose_dir must be an existing directory")
    if not math.isfinite(source_pose_fps) or source_pose_fps <= 0:
        raise ValueError("source_pose_fps must be finite and positive")
    if not math.isfinite(min_pose_confidence) or not 0 <= min_pose_confidence <= 1:
        raise ValueError("min_pose_confidence must be in [0,1]")
    if transition_steps < 2:
        raise ValueError("transition_steps must be at least two")

    from .external_pose import EXTERNAL_POSE_FORMAT_VERSION, body_geometry_frame_valid
    from .parts import WHOLEBODY133_NUM_JOINTS, WHOLEBODY133_ROUTING_JOINTS

    track_cache: dict[Path, tuple[dict[int, int], np.ndarray, np.ndarray]] = {}

    def load_track(path: Path) -> tuple[dict[int, int], np.ndarray, np.ndarray]:
        cached = track_cache.get(path)
        if cached is not None:
            return cached
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as artifact:
            required = {
                "format_version",
                "frame_ids",
                "source_fps",
                "keypoints",
                "scores",
                "bboxes",
            }
            if not required.issubset(artifact.files):
                raise ValueError(f"future-pose coverage artifact fields are invalid: {path}")
            version = np.asarray(artifact["format_version"])
            frame_ids = np.asarray(artifact["frame_ids"])
            artifact_fps = np.asarray(artifact["source_fps"])
            keypoints = np.asarray(artifact["keypoints"])
            scores = np.asarray(artifact["scores"])
            bboxes = np.asarray(artifact["bboxes"])
        if version.shape != () or int(version) != EXTERNAL_POSE_FORMAT_VERSION:
            raise ValueError(f"future-pose coverage artifact version is unsupported: {path}")
        if artifact_fps.shape != () or not math.isclose(
            float(artifact_fps), source_pose_fps, rel_tol=0, abs_tol=1e-6
        ):
            raise ValueError(f"future-pose coverage artifact FPS does not match: {path}")
        if (
            frame_ids.ndim != 1
            or not np.issubdtype(frame_ids.dtype, np.integer)
            or frame_ids.size == 0
            or np.any(frame_ids < 0)
            or np.any(frame_ids[1:] <= frame_ids[:-1])
        ):
            raise ValueError(f"future-pose coverage frame axis is invalid: {path}")
        if (
            keypoints.shape != (frame_ids.size, WHOLEBODY133_NUM_JOINTS, 2)
            or scores.shape != (frame_ids.size, WHOLEBODY133_NUM_JOINTS)
            or bboxes.shape != (frame_ids.size, 4)
            or not np.issubdtype(keypoints.dtype, np.floating)
            or not np.issubdtype(scores.dtype, np.floating)
            or not np.issubdtype(bboxes.dtype, np.floating)
            or not all(np.isfinite(value).all() for value in (keypoints, scores, bboxes))
            or np.any((scores < 0) | (scores > 1))
        ):
            raise ValueError(f"future-pose coverage pose arrays are invalid: {path}")
        geometry_valid = body_geometry_frame_valid(
            keypoints,
            scores,
            bboxes,
            min_confidence=min_pose_confidence,
        )
        result = (
            {int(frame): index for index, frame in enumerate(frame_ids)},
            scores,
            geometry_valid,
        )
        track_cache[path] = result
        return result

    annotations: dict[str, EgoExo4DSample] = {}
    for item in samples:
        sample = item.horizons[0] if isinstance(item, EgoExo4DAnnotationSample) else item
        key = annotation_key(sample.window.segment)
        previous = annotations.setdefault(key, sample)
        if previous.tracked_pose != sample.tracked_pose:
            raise ValueError("one annotation refers to inconsistent core pose artifacts")

    supervised_bins = 0
    covered_bins = 0
    routing_joint_slots = 0
    covered_routing_joint_slots = 0
    annotations_with_any_teacher = 0
    annotations_fully_covered = 0
    routing = np.asarray(WHOLEBODY133_ROUTING_JOINTS, dtype=np.int64)
    for sample in annotations.values():
        if sample.tracked_pose is None:
            raise ValueError("future-pose coverage requires every core pose artifact")
        core_rows, core_scores, core_geometry_valid = load_track(Path(sample.tracked_pose))
        refill_path = future_pose_dir / f"{sample.window.segment.take_uid}.npz"
        refill = load_track(refill_path) if refill_path.is_file() else None
        timestamps = build_future_pose_timestamps(
            sample.window.segment.start_time,
            sample.window.segment.end_time,
            transition_steps=transition_steps,
        )
        annotation_bins = 0
        annotation_covered = 0
        for timestamp in timestamps:
            frame = timestamp_to_frame(timestamp, source_pose_fps)
            if frame / source_pose_fps > sample.window.segment.end_time + 1e-9:
                continue
            annotation_bins += 1
            supervised_bins += 1
            routing_joint_slots += routing.size
            row = core_rows.get(frame)
            scores = core_scores
            geometry_valid = core_geometry_valid
            if row is None and refill is not None:
                refill_rows, refill_scores, refill_geometry_valid = refill
                row = refill_rows.get(frame)
                scores = refill_scores
                geometry_valid = refill_geometry_valid
            if row is None or not geometry_valid[row]:
                continue
            covered_bins += 1
            annotation_covered += 1
            covered_routing_joint_slots += int((scores[row, routing] >= min_pose_confidence).sum())
        annotations_with_any_teacher += int(annotation_covered > 0)
        annotations_fully_covered += int(annotation_covered == annotation_bins)

    return {
        "coverage_scope": (
            "exact_frame_geometry_and_raw_routing_confidence_before_spatial_and_observed_support"
        ),
        "annotations": len(annotations),
        "annotations_with_any_teacher": annotations_with_any_teacher,
        "annotations_fully_covered": annotations_fully_covered,
        "supervised_bins": supervised_bins,
        "covered_bins": covered_bins,
        "frame_coverage": covered_bins / supervised_bins if supervised_bins else 0.0,
        "routing_joint_slots": routing_joint_slots,
        "covered_routing_joint_slots": covered_routing_joint_slots,
        "routing_joint_coverage": (
            covered_routing_joint_slots / routing_joint_slots if routing_joint_slots else 0.0
        ),
    }


def merge_timestamp_groups(
    groups: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], tuple[torch.Tensor, ...]]:
    """Deduplicate timestamp groups and return gather indices into one ordered decode."""

    if not groups or any(not group for group in groups):
        raise ValueError("timestamp groups must be non-empty")
    by_key: dict[float, float] = {}
    for group in groups:
        for value in group:
            if not math.isfinite(value) or value < 0:
                raise ValueError("timestamps must be finite and non-negative")
            by_key.setdefault(round(float(value), 9), float(value))
    keys = sorted(by_key)
    key_to_index = {key: index for index, key in enumerate(keys)}
    indices = tuple(
        torch.tensor([key_to_index[round(float(value), 9)] for value in group], dtype=torch.long)
        for group in groups
    )
    return tuple(by_key[key] for key in keys), indices


def build_exo_spatial_transform(
    sample: EgoExo4DSample,
    timestamp: float,
    *,
    source_fps: float = 30.0,
    contract: SpatialFrameContract = DEFAULT_SPATIAL_FRAME_CONTRACT,
) -> ExoSpatialTransform:
    if sample.exo_calibration is None:
        raise ValueError("formal exo sample is missing gopro_calibs.csv")
    calibration = load_exo_camera_calibration(
        sample.exo_calibration,
        timestamp_to_frame(timestamp, source_fps),
        sample.exo_camera,
    )
    return ExoSpatialTransform(calibration, contract)


def interaction_target_key(sample: EgoExo4DSample) -> str:
    """Return a stable key shared by offline pseudo labels and the Dataset."""

    segment = sample.window.segment
    return (
        f"{segment.take_uid}|{segment.step_unique_id}|"
        f"{segment.start_time:.6f}|{sample.window.horizon:.6f}"
    )


def boxes_to_patch_mask(
    boxes: torch.Tensor,
    *,
    image_size: tuple[int, int],
    grid_size: tuple[int, int],
) -> torch.Tensor:
    """Map zero or more pixel-space xyxy boxes to the DINO patch grid."""

    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("boxes must have shape [N, 4] in pixel-space xyxy order")
    image_height, image_width = image_size
    grid_height, grid_width = grid_size
    if min(image_height, image_width, grid_height, grid_width) < 1:
        raise ValueError("image and patch-grid dimensions must be positive")
    if grid_height > image_height or grid_width > image_width:
        raise ValueError("patch grid cannot be larger than the image")
    if not boxes.is_floating_point() or not torch.isfinite(boxes).all():
        raise ValueError("boxes must contain finite floating coordinates")
    if boxes.shape[0] == 0:
        return torch.zeros(grid_height, grid_width, dtype=torch.float32)

    clipped = boxes.clone()
    clipped[:, 0::2].clamp_(0, image_width)
    clipped[:, 1::2].clamp_(0, image_height)
    clipped = clipped[(clipped[:, 2] > clipped[:, 0]) & (clipped[:, 3] > clipped[:, 1])]
    if clipped.shape[0] == 0:
        return torch.zeros(grid_height, grid_width, dtype=torch.float32)

    patch_width = image_width // grid_width
    patch_height = image_height // grid_height
    patch_x1 = torch.arange(grid_width, dtype=clipped.dtype) * patch_width
    patch_y1 = torch.arange(grid_height, dtype=clipped.dtype) * patch_height
    patch_y1, patch_x1 = torch.meshgrid(patch_y1, patch_x1, indexing="ij")
    patch_x2 = patch_x1 + patch_width
    patch_y2 = patch_y1 + patch_height
    overlaps = (
        (patch_x2[None] > clipped[:, 0, None, None])
        & (patch_x1[None] < clipped[:, 2, None, None])
        & (patch_y2[None] > clipped[:, 1, None, None])
        & (patch_y1[None] < clipped[:, 3, None, None])
    )
    return overlaps.any(dim=0).to(torch.float32)


def boxes_to_patch_confidence(
    boxes: torch.Tensor,
    confidence: torch.Tensor,
    *,
    image_size: tuple[int, int],
    grid_size: tuple[int, int],
) -> torch.Tensor:
    """Assign every patch the maximum confidence of an overlapping box."""

    if confidence.ndim != 1 or confidence.shape[0] != boxes.shape[0]:
        raise ValueError("confidence must contain one value per box")
    if not confidence.is_floating_point() or not torch.isfinite(confidence).all():
        raise ValueError("box confidence must be finite floating point")
    if ((confidence < 0) | (confidence > 1)).any():
        raise ValueError("box confidence must be in [0, 1]")
    if boxes.shape[0] == 0:
        return boxes_to_patch_mask(boxes, image_size=image_size, grid_size=grid_size)

    masks = torch.stack(
        [
            boxes_to_patch_mask(box[None], image_size=image_size, grid_size=grid_size)
            for box in boxes
        ]
    )
    return (masks * confidence[:, None, None]).amax(dim=0)


def detections_to_patch_targets(
    detections: Sequence[torch.Tensor],
    *,
    image_size: tuple[int, int],
    grid_size: tuple[int, int],
    min_confidence: float = 0.25,
    valid_patch_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Convert offline detector xyxy(+score) results into masks and visibility."""

    if not math.isfinite(min_confidence) or not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be in [0, 1]")
    if valid_patch_mask is not None and (
        valid_patch_mask.shape != grid_size or valid_patch_mask.dtype != torch.bool
    ):
        raise ValueError("valid_patch_mask must be boolean with the exact patch grid shape")
    masks = []
    valid = []
    frame_confidences = []
    for frame_detections in detections:
        if frame_detections.ndim != 2 or frame_detections.shape[1] not in (4, 5):
            raise ValueError("each detector result must have shape [N, 4] or [N, 5]")
        frame_detections = frame_detections.detach().to(device="cpu")
        boxes = frame_detections[:, :4].to(dtype=torch.float32)
        confidence = torch.ones(boxes.shape[0], dtype=torch.float32)
        if frame_detections.shape[1] == 5:
            confidence = frame_detections[:, 4]
            if not torch.isfinite(confidence).all() or ((confidence < 0) | (confidence > 1)).any():
                raise ValueError("detector confidence must be finite")
            keep = confidence >= min_confidence
            boxes = boxes[keep]
            confidence = confidence[keep].to(torch.float32)
        mask = boxes_to_patch_confidence(
            boxes,
            confidence,
            image_size=image_size,
            grid_size=grid_size,
        )
        if valid_patch_mask is not None:
            mask = mask * valid_patch_mask
        frame_confidence = float(mask.max()) if mask.numel() else 0.0
        masks.append(mask)
        valid.append(bool(mask.any()))
        frame_confidences.append(frame_confidence if mask.any() else 0.0)
    return {
        "mask": torch.stack(masks),
        "valid": torch.tensor(valid, dtype=torch.bool),
        "confidence": torch.tensor(frame_confidences, dtype=torch.float32),
        "image_size": torch.tensor(image_size, dtype=torch.long),
        "grid_size": torch.tensor(grid_size, dtype=torch.long),
    }


def generate_interaction_object_target(
    frames: torch.Tensor,
    prompts: Sequence[str],
    detector: Callable[[torch.Tensor, Sequence[str]], Sequence[torch.Tensor]],
    *,
    sample_key: str,
    scout_timestamps: Sequence[float],
    grid_size: tuple[int, int],
    min_confidence: float = 0.25,
    valid_patch_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Run an injected text-guided detector offline and convert only its boxes."""

    if frames.ndim != 4 or frames.shape[1] != 3:
        raise ValueError("frames must have shape [T, 3, H, W]")
    if not prompts or any(not prompt.strip() for prompt in prompts):
        raise ValueError("at least one non-empty interaction-object prompt is required")
    if (
        not sample_key
        or len(scout_timestamps) != frames.shape[0]
        or any(not math.isfinite(timestamp) or timestamp < 0 for timestamp in scout_timestamps)
    ):
        raise ValueError("sample key and one finite scout timestamp per frame are required")
    detections = detector(frames, prompts)
    if len(detections) != frames.shape[0]:
        raise ValueError("detector must return one result per frame")
    target = detections_to_patch_targets(
        detections,
        image_size=(frames.shape[2], frames.shape[3]),
        grid_size=grid_size,
        min_confidence=min_confidence,
        valid_patch_mask=valid_patch_mask,
    )
    target["sample_key"] = sample_key
    target["scout_timestamps"] = torch.tensor(scout_timestamps, dtype=torch.float64)
    return target


def stable_text_detections(
    frames: torch.Tensor,
    prompts: Sequence[str],
    detector: Callable[[torch.Tensor, Sequence[str]], Sequence[torch.Tensor]],
    *,
    resize_scale: float = 0.9,
    brightness_scale: float = 0.85,
    min_stability_iou: float = 0.5,
) -> Sequence[torch.Tensor]:
    """Down-weight boxes that move under mild deterministic image perturbations."""

    if frames.ndim != 4 or frames.shape[1] != 3 or not frames.is_floating_point():
        raise ValueError("frames must contain floating point [T, 3, H, W] RGB")
    if not (0 < resize_scale < 1 and 0 < brightness_scale < 1):
        raise ValueError("stability perturbation scales must be in (0, 1)")
    if not math.isfinite(min_stability_iou) or not 0 <= min_stability_iou <= 1:
        raise ValueError("min_stability_iou must be in [0, 1]")
    height, width = frames.shape[-2:]
    scaled_height = max(1, round(height * resize_scale))
    scaled_width = max(1, round(width * resize_scale))
    resized = F.interpolate(
        frames,
        size=(scaled_height, scaled_width),
        mode="bilinear",
        align_corners=False,
    )
    top = (height - scaled_height) // 2
    left = (width - scaled_width) // 2
    scaled_frames = torch.zeros_like(frames)
    scaled_frames[..., top : top + scaled_height, left : left + scaled_width] = resized
    predictions = [detector(frames, prompts), detector(frames.mul(brightness_scale), prompts)]
    scaled_predictions = detector(scaled_frames, prompts)
    remapped_predictions = []
    scale_y = scaled_height / height
    scale_x = scaled_width / width
    for detected in scaled_predictions:
        remapped = detected.detach().to(device="cpu", dtype=torch.float32).clone()
        if remapped.ndim != 2 or remapped.shape[1] != 5:
            raise ValueError("stability filtering requires detector results shaped [N, 5]")
        remapped[:, 0:4:2] = (remapped[:, 0:4:2] - left) / scale_x
        remapped[:, 1:4:2] = (remapped[:, 1:4:2] - top) / scale_y
        remapped_predictions.append(remapped)
    predictions.append(tuple(remapped_predictions))
    if any(len(prediction) != frames.shape[0] for prediction in predictions):
        raise ValueError("detector must return one result per frame and perturbation")

    stable = []
    for frame_index in range(frames.shape[0]):
        base = predictions[0][frame_index].detach().to(device="cpu", dtype=torch.float32).clone()
        if base.ndim != 2 or base.shape[1] != 5:
            raise ValueError("stability filtering requires detector results shaped [N, 5]")
        if base.shape[0] == 0:
            stable.append(base)
            continue
        base_boxes = base[:, :4]
        agreement = torch.ones(base.shape[0])
        conservative_confidence = base[:, 4].clone()
        for prediction in predictions[1:]:
            candidate = prediction[frame_index].detach().to(device="cpu", dtype=torch.float32)
            if candidate.ndim != 2 or candidate.shape[1] != 5:
                raise ValueError("stability filtering requires detector results shaped [N, 5]")
            if candidate.shape[0] == 0:
                agreement.zero_()
                break
            candidate_boxes = candidate[:, :4]
            left_top = torch.maximum(base_boxes[:, None, :2], candidate_boxes[None, :, :2])
            right_bottom = torch.minimum(base_boxes[:, None, 2:], candidate_boxes[None, :, 2:])
            intersection = (right_bottom - left_top).clamp_min(0).prod(dim=-1)
            base_area = (base_boxes[:, 2:] - base_boxes[:, :2]).clamp_min(0).prod(dim=-1)
            candidate_area = (
                (candidate_boxes[:, 2:] - candidate_boxes[:, :2]).clamp_min(0).prod(dim=-1)
            )
            iou = intersection / (
                base_area[:, None] + candidate_area[None] - intersection
            ).clamp_min(1e-8)
            matched_iou, matched_index = iou.max(dim=1)
            agreement = torch.minimum(agreement, matched_iou)
            conservative_confidence = torch.minimum(
                conservative_confidence, candidate[matched_index, 4]
            )
        base[:, 4] = conservative_confidence * agreement
        base[agreement < min_stability_iou, 4] = 0
        stable.append(base)
    return stable


def read_video_frames(
    path: str | Path, timestamps: Sequence[float]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode nearest RGB frames from one video without scanning from frame zero."""

    if not timestamps or any(not math.isfinite(time) or time < 0 for time in timestamps):
        raise ValueError("video timestamps must be non-empty, finite, and non-negative")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        import av
    except ImportError as error:
        raise RuntimeError("Install av to decode Ego-Exo4D videos") from error

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 30.0
        tolerance = 0.55 / fps
        seek_time = max(0.0, min(timestamps) - 1.0)
        container.seek(
            int(seek_time / float(stream.time_base)),
            stream=stream,
            any_frame=False,
            backward=True,
        )
        decoded: list[tuple[float, torch.Tensor]] = []
        stop_time = max(timestamps) + 1 / fps
        for frame in container.decode(stream):
            frame_time = frame.time
            if frame_time is None and frame.pts is not None:
                frame_time = float(frame.pts * stream.time_base)
            if frame_time is None or frame_time < min(timestamps) - 1 / fps:
                continue
            image = torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1)
            decoded.append((float(frame_time), image.to(torch.float32) / 255))
            if frame_time > stop_time:
                break
    if not decoded:
        raise ValueError(f"no decodable frames near the requested timestamps: {path}")

    decoded_times = torch.tensor([item[0] for item in decoded])
    target_times = torch.tensor(timestamps)
    distances = (target_times[:, None] - decoded_times[None]).abs()
    nearest_distance, nearest_index = distances.min(dim=1)
    valid = nearest_distance <= tolerance
    frames = torch.stack([decoded[index][1] for index in nearest_index.tolist()])
    frames = torch.where(valid[:, None, None, None], frames, torch.zeros_like(frames))
    return frames, valid


def probe_video_frames(
    path: str | Path, timestamps: Sequence[float]
) -> tuple[tuple[int, int], torch.Tensor]:
    """Check exact frame availability and size without converting decoded pixels to tensors."""

    if not timestamps or any(not math.isfinite(time) or time < 0 for time in timestamps):
        raise ValueError("video timestamps must be non-empty, finite, and non-negative")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        import av
    except ImportError as error:
        raise RuntimeError("Install av to decode Ego-Exo4D videos") from error

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 30.0
        tolerance = 0.55 / fps
        minimum = min(timestamps)
        container.seek(
            int(max(0.0, minimum - 1.0) / float(stream.time_base)),
            stream=stream,
            any_frame=False,
            backward=True,
        )
        decoded_times: list[float] = []
        image_size: tuple[int, int] | None = None
        stop_time = max(timestamps) + 1 / fps
        for frame in container.decode(stream):
            frame_time = frame.time
            if frame_time is None and frame.pts is not None:
                frame_time = float(frame.pts * stream.time_base)
            if frame_time is None or frame_time < minimum - 1 / fps:
                continue
            current_size = (int(frame.height), int(frame.width))
            if min(current_size) < 2 or (image_size is not None and current_size != image_size):
                raise ValueError(f"video frame dimensions are invalid or unstable: {path}")
            image_size = current_size
            decoded_times.append(float(frame_time))
            if frame_time > stop_time:
                break
    if not decoded_times or image_size is None:
        raise ValueError(f"no decodable frames near the requested timestamps: {path}")

    decoded = torch.tensor(decoded_times)
    target = torch.tensor(timestamps)
    nearest_distance = (target[:, None] - decoded[None]).abs().amin(dim=1)
    return image_size, nearest_distance <= tolerance


class EgoExo4DAnticipationDataset(Dataset[dict[str, Any]]):
    """Materialize one annotation item, keeping its four horizons together."""

    def __init__(
        self,
        samples: Sequence[EgoExo4DAnnotationSample | EgoExo4DSample],
        *,
        label_mapping: Mapping[int, int],
        class_text_embeddings: torch.Tensor,
        num_classes: int,
        interaction_targets: Mapping[str, Mapping[str, Any]] | None = None,
        future_pose_dir: str | Path | None = None,
        future_transition_steps: int = FUTURE_POSE_TRANSITION_STEPS,
        observation_frames: int = 60,
        model_fps: float = 15.0,
        source_pose_fps: float = 15.0,
        min_pose_confidence: float = 0.2,
        scout_frames: int = 4,
        interaction_patch_size: int = 14,
        video_reader: Callable[
            [str | Path, Sequence[float]], tuple[torch.Tensor, torch.Tensor]
        ] = read_video_frames,
    ) -> None:
        if min(num_classes, observation_frames, scout_frames, interaction_patch_size) < 1:
            raise ValueError("Dataset class and frame dimensions must be positive")
        if future_transition_steps < 2:
            raise ValueError("future_transition_steps must be at least two")
        if future_pose_dir is not None and not Path(future_pose_dir).is_dir():
            raise ValueError("future_pose_dir must be an existing directory")
        if not all(math.isfinite(value) and value > 0 for value in (model_fps, source_pose_fps)):
            raise ValueError("Dataset frame rates must be finite and positive")
        if not math.isfinite(min_pose_confidence) or not 0 <= min_pose_confidence <= 1:
            raise ValueError("min_pose_confidence must be in [0,1]")
        mapped_labels = set(label_mapping.values())
        if mapped_labels != set(range(num_classes)):
            raise ValueError("label mapping must cover every contiguous model class")
        if (
            class_text_embeddings.ndim != 2
            or class_text_embeddings.shape[0] != num_classes
            or not class_text_embeddings.is_floating_point()
            or not torch.isfinite(class_text_embeddings).all()
            or (class_text_embeddings.norm(dim=-1) <= 1e-8).any()
        ):
            raise ValueError("prototype rows must match num_classes and be finite and non-zero")
        for item in samples:
            sample = item.horizons[0] if isinstance(item, EgoExo4DAnnotationSample) else item
            mapped = label_mapping.get(sample.window.segment.step_unique_id)
            if mapped is None or mapped != sample.label_id:
                raise ValueError("sample label does not match the experiment label mapping")
        self.samples = tuple(samples)
        self.interaction_targets = interaction_targets
        self.future_pose_dir = Path(future_pose_dir) if future_pose_dir is not None else None
        self.future_transition_steps = future_transition_steps
        self.observation_frames = observation_frames
        self.model_fps = model_fps
        self.source_pose_fps = source_pose_fps
        self.min_pose_confidence = min_pose_confidence
        self.scout_frames = scout_frames
        self.interaction_patch_size = interaction_patch_size
        self.video_reader = video_reader

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.samples[index]
        if not isinstance(item, EgoExo4DAnnotationSample):
            # Compatibility for callers materializing a single diagnostic window.
            return self._materialize_sample(item)
        horizons = self._materialize_annotation(item)
        result: dict[str, Any] = {
            "annotation_key": annotation_key(item.group.segment),
            "sample_key": [horizon["sample_key"] for horizon in horizons],
            "target": torch.tensor(item.label_id, dtype=torch.long),
            "horizon": torch.tensor(REQUIRED_HORIZONS, dtype=torch.float32),
        }
        for name in horizons[0]:
            if name in result or name in {"target", "horizon", "sample_key"}:
                continue
            values = [horizon[name] for horizon in horizons]
            result[name] = torch.stack(values) if isinstance(values[0], torch.Tensor) else values
        return result

    def _materialize_annotation(self, item: EgoExo4DAnnotationSample) -> list[dict[str, Any]]:
        first = item.horizons[0]
        shared_dependencies = (
            first.exo_video,
            first.exo_camera,
            first.exo_calibration,
            first.tracked_pose,
        )
        if any(
            (sample.exo_video, sample.exo_camera, sample.exo_calibration, sample.tracked_pose)
            != shared_dependencies
            for sample in item.horizons[1:]
        ):
            raise ValueError("one annotation must share RGB, calibration, and pose dependencies")
        observation_groups = tuple(
            build_observation_timestamps(
                sample.window,
                num_frames=self.observation_frames,
                fps=self.model_fps,
            )
            for sample in item.horizons
        )
        merged_times, gather_indices = merge_timestamp_groups(observation_groups)
        exo_video, exo_valid = self.video_reader(first.exo_video, merged_times)
        if not exo_valid.all():
            raise ValueError("the causal exo observation windows have missing RGB frames")
        source_image_size = tuple(exo_video.shape[-2:])
        spatial_transform = None
        if first.exo_calibration is not None:
            spatial_transform = build_exo_spatial_transform(
                first,
                merged_times[0],
                source_fps=self.source_pose_fps,
            )
            exo_video = spatial_transform.transform_frames(exo_video)
            scene_patch_valid = patch_valid_mask(
                spatial_transform.valid_pixel_mask(source_image_size),
                self.interaction_patch_size,
            )
        else:
            scene_patch_valid = patch_valid_mask(
                torch.ones(exo_video.shape[-2:], dtype=torch.bool),
                self.interaction_patch_size,
            )
        if first.tracked_pose is None:
            raise ValueError("every training sample requires an external WholeBody133 track")
        from .external_pose import load_wholebody_track

        future_times = (
            build_future_pose_timestamps(
                first.window.segment.start_time,
                first.window.segment.end_time,
                transition_steps=self.future_transition_steps,
            )
            if self.future_pose_dir is not None
            else None
        )
        if future_times is None:
            pose_times = merged_times
            observation_pose_indices = torch.arange(len(merged_times), dtype=torch.long)
            future_pose_indices = None
        else:
            pose_times, (observation_pose_indices, future_pose_indices) = merge_timestamp_groups(
                (merged_times, future_times)
            )
        all_core_pose = load_wholebody_track(
            first.tracked_pose,
            pose_times,
            source_fps=self.source_pose_fps,
            spatial_transform=spatial_transform,
            image_size=source_image_size,
            min_confidence=self.min_pose_confidence,
        )
        merged_pose = SampledPose(
            values=all_core_pose.values.index_select(0, observation_pose_indices),
            valid=all_core_pose.valid.index_select(0, observation_pose_indices),
            source_frames=tuple(
                all_core_pose.source_frames[index] for index in observation_pose_indices.tolist()
            ),
        )
        future_pose = (
            self._complete_future_pose(
                first,
                future_times,
                SampledPose(
                    values=all_core_pose.values.index_select(0, future_pose_indices),
                    valid=all_core_pose.valid.index_select(0, future_pose_indices),
                    source_frames=tuple(
                        all_core_pose.source_frames[index] for index in future_pose_indices.tolist()
                    ),
                ),
                spatial_transform=spatial_transform,
                image_size=source_image_size,
            )
            if future_times is not None and future_pose_indices is not None
            else None
        )
        results = []
        for sample, times, indices in zip(item.horizons, observation_groups, gather_indices):
            pose = SampledPose(
                values=merged_pose.values.index_select(0, indices),
                valid=merged_pose.valid.index_select(0, indices),
                source_frames=tuple(merged_pose.source_frames[index] for index in indices.tolist()),
            )
            results.append(
                self._assemble_sample(
                    sample,
                    times,
                    exo_video.index_select(0, indices),
                    pose,
                    scene_patch_valid,
                    future_pose,
                )
            )
        return results

    def _materialize_sample(self, sample: EgoExo4DSample) -> dict[str, Any]:
        observation_times = build_observation_timestamps(
            sample.window, num_frames=self.observation_frames, fps=self.model_fps
        )
        exo_video, exo_valid = self.video_reader(sample.exo_video, observation_times)
        if not exo_valid.all():
            raise ValueError("the causal exo observation window has missing RGB frames")
        source_image_size = tuple(exo_video.shape[-2:])
        spatial_transform = None
        if sample.exo_calibration is not None:
            spatial_transform = build_exo_spatial_transform(
                sample,
                observation_times[0],
                source_fps=self.source_pose_fps,
            )
            exo_video = spatial_transform.transform_frames(exo_video)
            scene_patch_valid = patch_valid_mask(
                spatial_transform.valid_pixel_mask(source_image_size),
                self.interaction_patch_size,
            )
        else:
            scene_patch_valid = patch_valid_mask(
                torch.ones(exo_video.shape[-2:], dtype=torch.bool),
                self.interaction_patch_size,
            )
        if sample.tracked_pose is None:
            raise ValueError("every training sample requires an external WholeBody133 track")
        from .external_pose import load_wholebody_track

        future_times = (
            build_future_pose_timestamps(
                sample.window.segment.start_time,
                sample.window.segment.end_time,
                transition_steps=self.future_transition_steps,
            )
            if self.future_pose_dir is not None
            else None
        )
        if future_times is None:
            pose_times = observation_times
            observation_pose_indices = torch.arange(len(observation_times), dtype=torch.long)
            future_pose_indices = None
        else:
            pose_times, (observation_pose_indices, future_pose_indices) = merge_timestamp_groups(
                (observation_times, future_times)
            )
        all_core_pose = load_wholebody_track(
            sample.tracked_pose,
            pose_times,
            source_fps=self.source_pose_fps,
            spatial_transform=spatial_transform,
            image_size=source_image_size,
            min_confidence=self.min_pose_confidence,
        )
        tracked_pose = SampledPose(
            values=all_core_pose.values.index_select(0, observation_pose_indices),
            valid=all_core_pose.valid.index_select(0, observation_pose_indices),
            source_frames=tuple(
                all_core_pose.source_frames[index] for index in observation_pose_indices.tolist()
            ),
        )
        future_pose = (
            self._complete_future_pose(
                sample,
                future_times,
                SampledPose(
                    values=all_core_pose.values.index_select(0, future_pose_indices),
                    valid=all_core_pose.valid.index_select(0, future_pose_indices),
                    source_frames=tuple(
                        all_core_pose.source_frames[index] for index in future_pose_indices.tolist()
                    ),
                ),
                spatial_transform=spatial_transform,
                image_size=source_image_size,
            )
            if future_times is not None and future_pose_indices is not None
            else None
        )

        return self._assemble_sample(
            sample,
            observation_times,
            exo_video,
            tracked_pose,
            scene_patch_valid,
            future_pose,
        )

    def _complete_future_pose(
        self,
        sample: EgoExo4DSample,
        timestamps: Sequence[float],
        core_pose: SampledPose,
        *,
        spatial_transform: ExoSpatialTransform | None,
        image_size: tuple[int, int],
    ) -> SampledPose:
        """Fill only absent exact target frames from the isolated future artifact."""

        if self.future_pose_dir is None:
            raise RuntimeError("future pose completion requires future_pose_dir")
        future_path = self.future_pose_dir / f"{sample.window.segment.take_uid}.npz"
        if future_path.is_file():
            from .external_pose import load_wholebody_track

            refill_pose = load_wholebody_track(
                future_path,
                timestamps,
                source_fps=self.source_pose_fps,
                spatial_transform=spatial_transform,
                image_size=image_size,
                min_confidence=self.min_pose_confidence,
                max_frame_delta=0,
            )
        else:
            refill_pose = SampledPose(
                values=torch.zeros_like(core_pose.values),
                valid=torch.zeros_like(core_pose.valid),
                source_frames=(None,) * len(timestamps),
            )
        target_frames = [timestamp_to_frame(value, self.source_pose_fps) for value in timestamps]
        core_present = torch.tensor(
            [frame == target for frame, target in zip(core_pose.source_frames, target_frames)],
            dtype=torch.bool,
        )
        refill_present = torch.tensor(
            [frame is not None for frame in refill_pose.source_frames], dtype=torch.bool
        )
        use_refill = ~core_present & refill_present
        values = torch.where(use_refill[:, None, None], refill_pose.values, core_pose.values)
        valid = torch.where(use_refill[:, None], refill_pose.valid, core_pose.valid)
        available = core_present | refill_present
        timeline_valid = torch.tensor(
            [
                timestamp_to_frame(value, self.source_pose_fps) / self.source_pose_fps
                <= sample.window.segment.end_time + 1e-9
                for value in timestamps
            ],
            dtype=torch.bool,
        )
        valid = valid & available[:, None] & timeline_valid[:, None]
        values = torch.where(valid[..., None], values, torch.zeros_like(values))
        source_frames = tuple(
            refill if use else core
            for use, core, refill in zip(
                use_refill.tolist(), core_pose.source_frames, refill_pose.source_frames
            )
        )
        return SampledPose(values=values, valid=valid, source_frames=source_frames)

    def _assemble_sample(
        self,
        sample: EgoExo4DSample,
        observation_times: Sequence[float],
        exo_video: torch.Tensor,
        tracked_pose: SampledPose,
        scene_patch_valid: torch.Tensor,
        future_pose: SampledPose | None = None,
    ) -> dict[str, Any]:
        result = {
            "sample_key": interaction_target_key(sample),
            "exo_video": exo_video,
            "tracked_pose": tracked_pose.values,
            "scene_patch_valid": scene_patch_valid,
            "horizon": torch.tensor(sample.window.horizon, dtype=torch.float32),
            "target": torch.tensor(sample.label_id, dtype=torch.long),
        }
        if future_pose is not None:
            from .parts import WHOLEBODY133_ROUTING_JOINTS

            routing = torch.zeros(future_pose.valid.shape[-1], dtype=torch.bool)
            routing[list(WHOLEBODY133_ROUTING_JOINTS)] = True
            observed_support = tracked_pose.valid.any(dim=0)
            teacher_valid = future_pose.valid & observed_support[None] & routing[None]
            result["future_pose2d_target"] = torch.where(
                teacher_valid[..., None],
                future_pose.values[..., :2],
                torch.zeros_like(future_pose.values[..., :2]),
            )
            result["future_pose2d_valid"] = teacher_valid
        if self.interaction_targets is None:
            return result

        sample_key = interaction_target_key(sample)
        target = self.interaction_targets.get(sample_key)
        if target is None:
            grid_height = exo_video.shape[-2] // self.interaction_patch_size
            grid_width = exo_video.shape[-1] // self.interaction_patch_size
            if min(grid_height, grid_width) < 1:
                raise ValueError("exo RGB is smaller than the interaction patch size")
            result["interaction_object_mask"] = torch.zeros(
                self.scout_frames, grid_height, grid_width, dtype=torch.float32
            )
            result["interaction_object_valid"] = torch.zeros(self.scout_frames, dtype=torch.bool)
            result["interaction_object_confidence"] = torch.zeros(
                self.scout_frames, dtype=torch.float32
            )
            return result
        object_mask = target.get("mask")
        object_valid = target.get("valid")
        object_confidence = target.get("confidence")
        image_size = target.get("image_size")
        grid_size = target.get("grid_size")
        target_sample_key = target.get("sample_key")
        target_timestamps = target.get("scout_timestamps")
        expected_scout_indices = scout_frame_indices(self.observation_frames, self.scout_frames)
        expected_scout_timestamps = torch.tensor(
            observation_times, dtype=torch.float64
        ).index_select(0, expected_scout_indices)
        if target_sample_key != sample_key:
            raise ValueError("interaction-object target sample key does not match the sample")
        if (
            not isinstance(image_size, torch.Tensor)
            or image_size.shape != (2,)
            or image_size.dtype != torch.long
            or tuple(image_size.tolist()) != exo_video.shape[-2:]
        ):
            raise ValueError("interaction-object target image size does not match exo RGB")
        if (
            not isinstance(grid_size, torch.Tensor)
            or grid_size.shape != (2,)
            or grid_size.dtype != torch.long
            or (grid_size < 1).any()
        ):
            raise ValueError("interaction-object target needs a positive two-dimensional grid")
        expected_mask_shape = (self.scout_frames, *grid_size.tolist())
        if not isinstance(object_mask, torch.Tensor) or object_mask.shape != expected_mask_shape:
            raise ValueError("interaction-object mask does not match scout frames and exact grid")
        if (
            not isinstance(target_timestamps, torch.Tensor)
            or target_timestamps.shape != (self.scout_frames,)
            or not target_timestamps.is_floating_point()
            or not torch.isfinite(target_timestamps).all()
            or not torch.allclose(
                target_timestamps.to(torch.float64), expected_scout_timestamps, atol=1e-6, rtol=0
            )
        ):
            raise ValueError("interaction-object target timestamps do not match model scout frames")
        if (
            not isinstance(object_valid, torch.Tensor)
            or object_valid.shape != (self.scout_frames,)
            or object_valid.dtype != torch.bool
        ):
            raise ValueError("interaction-object validity must match scout frames")
        if (
            not isinstance(object_confidence, torch.Tensor)
            or object_confidence.shape != (self.scout_frames,)
            or not object_confidence.is_floating_point()
            or not torch.isfinite(object_confidence).all()
            or ((object_confidence < 0) | (object_confidence > 1)).any()
            or (object_valid & (object_confidence <= 0)).any()
            or (~object_valid & (object_confidence != 0)).any()
        ):
            raise ValueError("interaction-object confidence must match valid scout frames")
        object_mask = object_mask.to(torch.float32)
        if (
            not torch.isfinite(object_mask).all()
            or ((object_mask < 0) | (object_mask > 1)).any()
            or (object_valid & ~object_mask.gt(0).flatten(1).any(dim=-1)).any()
            or (object_mask.gt(0) & ~scene_patch_valid).any()
        ):
            raise ValueError("valid interaction-object masks need finite positive patches")

        result["interaction_object_mask"] = object_mask
        result["interaction_object_valid"] = object_valid
        result["interaction_object_confidence"] = object_confidence.to(torch.float32)
        return result
