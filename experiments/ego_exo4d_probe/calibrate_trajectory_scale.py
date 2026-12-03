from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import torch

from skeleton_future_anticipation.config import SkeletonFutureConfig
from skeleton_future_anticipation.ego_exo4d import (
    REQUIRED_HORIZONS,
    CorePreflightContract,
    EgoExo4DAnnotationSample,
    EgoExo4DAnticipationDataset,
    SampledPose,
    build_exo_spatial_transform,
    build_future_pose_timestamps,
    build_observation_timestamps,
    file_sha256,
    load_label_mapping,
    load_take_streams,
    merge_timestamp_groups,
    summarize_future_pose_coverage,
)
from skeleton_future_anticipation.external_pose import load_wholebody_track
from skeleton_future_anticipation.losses import part_balanced_trajectory_statistics
from skeleton_future_anticipation.parts import WHOLEBODY133_ROUTING_JOINTS
from skeleton_future_anticipation.training import (
    _build_samples_from_manifest,
    _validate_future_pose_identity_artifacts,
)


def _core_image_size(path: Path) -> tuple[int, int]:
    with np.load(path, allow_pickle=False) as artifact:
        image_size = np.asarray(artifact["image_size"])
    if image_size.shape != (2,) or not np.issubdtype(image_size.dtype, np.integer):
        raise ValueError(f"core pose image size is invalid: {path}")
    result = tuple(int(value) for value in image_size)
    if min(result) < 2:
        raise ValueError(f"core pose image size is invalid: {path}")
    return result


def _trajectory_records(
    dataset: EgoExo4DAnticipationDataset,
    item: EgoExo4DAnnotationSample,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Yield the exact pose-only tensors used by the training trajectory loss."""

    first = item.horizons[0]
    if first.tracked_pose is None:
        raise ValueError("trajectory calibration requires a frozen core pose")
    shared_dependencies = (first.exo_camera, first.exo_calibration, first.tracked_pose)
    if any(
        (sample.exo_camera, sample.exo_calibration, sample.tracked_pose) != shared_dependencies
        for sample in item.horizons[1:]
    ):
        raise ValueError("one annotation must share calibration and pose dependencies")

    observation_groups = tuple(
        build_observation_timestamps(
            sample.window,
            num_frames=dataset.observation_frames,
            fps=dataset.model_fps,
        )
        for sample in item.horizons
    )
    merged_times, gather_indices = merge_timestamp_groups(observation_groups)
    image_size = _core_image_size(first.tracked_pose)
    spatial_transform = (
        build_exo_spatial_transform(
            first,
            merged_times[0],
            source_fps=dataset.source_pose_fps,
        )
        if first.exo_calibration is not None
        else None
    )
    future_times = build_future_pose_timestamps(
        first.window.segment.start_time,
        first.window.segment.end_time,
        transition_steps=dataset.future_transition_steps,
    )
    pose_times, (observation_indices, future_indices) = merge_timestamp_groups(
        (merged_times, future_times)
    )
    all_core_pose = load_wholebody_track(
        first.tracked_pose,
        pose_times,
        source_fps=dataset.source_pose_fps,
        spatial_transform=spatial_transform,
        image_size=image_size,
        min_confidence=dataset.min_pose_confidence,
    )
    merged_pose = SampledPose(
        values=all_core_pose.values.index_select(0, observation_indices),
        valid=all_core_pose.valid.index_select(0, observation_indices),
        source_frames=tuple(
            all_core_pose.source_frames[index] for index in observation_indices.tolist()
        ),
    )
    future_pose = dataset._complete_future_pose(
        first,
        future_times,
        SampledPose(
            values=all_core_pose.values.index_select(0, future_indices),
            valid=all_core_pose.valid.index_select(0, future_indices),
            source_frames=tuple(
                all_core_pose.source_frames[index] for index in future_indices.tolist()
            ),
        ),
        spatial_transform=spatial_transform,
        image_size=image_size,
    )

    for sample, times, indices in zip(
        item.horizons, observation_groups, gather_indices, strict=True
    ):
        tracked_pose = SampledPose(
            values=merged_pose.values.index_select(0, indices),
            valid=merged_pose.valid.index_select(0, indices),
            source_frames=tuple(merged_pose.source_frames[index] for index in indices.tolist()),
        )
        assembled = dataset._assemble_sample(
            sample,
            times,
            torch.empty(0),
            tracked_pose,
            torch.empty(0, dtype=torch.bool),
            future_pose,
        )
        yield (
            tracked_pose.values,
            assembled["future_pose2d_target"],
            assembled["future_pose2d_valid"],
        )


def constant_last_pose(
    tracked_pose: torch.Tensor,
    *,
    transition_steps: int,
    min_pose_confidence: float,
) -> torch.Tensor:
    if tracked_pose.ndim != 3 or tracked_pose.shape[1:] != (133, 3):
        raise ValueError("tracked pose must have shape [T,133,3]")
    if transition_steps < 2:
        raise ValueError("transition_steps must be at least two")
    routing = torch.zeros(133, device=tracked_pose.device, dtype=torch.bool)
    routing[list(WHOLEBODY133_ROUTING_JOINTS)] = True
    valid = (
        torch.isfinite(tracked_pose[..., :2]).all(dim=-1)
        & torch.isfinite(tracked_pose[..., 2])
        & (tracked_pose[..., 2] >= min_pose_confidence)
        & routing[None]
    )
    times = torch.arange(tracked_pose.shape[0], device=tracked_pose.device)[:, None]
    last_index = torch.where(valid, times, -torch.ones_like(times)).amax(dim=0)
    positions = tracked_pose[..., :2].gather(
        0,
        last_index.clamp_min(0)[None, :, None].expand(1, -1, 2),
    )[0]
    positions = torch.where((last_index >= 0)[:, None], positions, torch.zeros_like(positions))
    prediction = positions[None].expand(transition_steps, -1, -1)
    return torch.where(routing[None, :, None], prediction, torch.zeros_like(prediction))


def trajectory_scale_statistics(
    records: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    beta: float,
    transition_steps: int,
    min_pose_confidence: float,
) -> dict[str, float | int]:
    sums: list[float] = []
    count = 0
    windows = 0
    with torch.no_grad():
        for tracked_pose, target, valid in records:
            prediction = constant_last_pose(
                tracked_pose,
                transition_steps=transition_steps,
                min_pose_confidence=min_pose_confidence,
            )
            value, supported = part_balanced_trajectory_statistics(
                prediction[None].double(),
                target[None].double(),
                valid[None],
                beta=beta,
            )
            sums.append(float(value))
            count += int(supported.item())
            windows += 1
    total = math.fsum(sums)
    if count < 1 or not math.isfinite(total) or total <= 0:
        raise ValueError("constant-last trajectory calibration has no positive support")
    scale = total / count
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("constant-last trajectory scale is invalid")
    return {
        "trajectory_scale": scale,
        "trajectory_sum": total,
        "trajectory_count": count,
        "horizon_windows": windows,
    }


def _train_future_artifact_sha256(
    directory: Path,
    samples: list[EgoExo4DAnnotationSample],
) -> tuple[str, int]:
    """Hash only artifacts referenced by train, including expected absences."""

    take_uids = sorted({sample.group.segment.take_uid for sample in samples})
    digest = hashlib.sha256()
    artifacts = 0
    for take_uid in take_uids:
        for suffix in (".npz", ".npz.json"):
            path = directory / f"{take_uid}{suffix}"
            digest.update(f"{take_uid}{suffix}".encode())
            digest.update(b"\0")
            if path.is_file():
                digest.update(file_sha256(path).encode("ascii"))
                artifacts += int(suffix == ".npz")
            else:
                digest.update(b"MISSING")
            digest.update(b"\0")
    return digest.hexdigest(), artifacts


def calibrate(args: argparse.Namespace) -> dict[str, object]:
    mapping = load_label_mapping(args.label_mapping)
    mapping_sha256 = file_sha256(args.label_mapping)
    metadata_path = args.label_mapping.with_suffix(args.label_mapping.suffix + ".metadata.json")
    if not metadata_path.is_file():
        raise ValueError("trajectory calibration requires final mapping metadata")
    mapping_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        mapping_metadata.get("stage") != "final_usable_vocabulary"
        or mapping_metadata.get("source_split") != "train"
        or mapping_metadata.get("mapping_sha256") != mapping_sha256
        or mapping_metadata.get("train_annotations_sha256") != file_sha256(args.train_annotations)
        or mapping_metadata.get("takes_sha256") != file_sha256(args.takes)
        or mapping_metadata.get("num_classes") != len(mapping)
        or not isinstance(mapping_metadata.get("calibration_manifest_sha256"), str)
        or len(mapping_metadata["calibration_manifest_sha256"]) != 64
    ):
        raise ValueError("trajectory calibration requires the train-only final mapping")
    contract = CorePreflightContract.from_mapping(mapping_metadata.get("preflight_contract", {}))
    if any(mapping_metadata.get(name) != value for name, value in contract.to_dict().items()):
        raise ValueError("final mapping contains inconsistent preflight contract metadata")
    config = SkeletonFutureConfig(num_classes=len(mapping), experiment_variant="full")
    if contract.observation_frames != config.observation_frames or contract.model_fps != config.fps:
        raise ValueError("training manifest temporal contract differs from the full model")
    streams = load_take_streams(args.takes)
    samples = _build_samples_from_manifest(
        args.train_usable_manifest,
        args.train_annotations,
        args.label_mapping,
        mapping,
        args.takes,
        streams,
        split="train",
        contract=contract,
        data_root=args.data_root,
        tracked_pose_dir=args.train_tracked_pose_dir,
        limit=None,
        expected_calibration_manifest_sha256=mapping_metadata.get("calibration_manifest_sha256"),
    )
    future_sha256, future_artifacts = _train_future_artifact_sha256(
        args.train_future_pose_dir, samples
    )
    identity = _validate_future_pose_identity_artifacts(samples, args.train_future_pose_dir)
    coverage = summarize_future_pose_coverage(
        samples,
        future_pose_dir=args.train_future_pose_dir,
        source_pose_fps=contract.source_pose_fps,
        transition_steps=config.future_transition_steps,
    )
    if min(coverage["frame_coverage"], coverage["routing_joint_coverage"]) < 0.99:
        raise ValueError(f"train future pose coverage is below 0.99: {coverage}")
    dataset = EgoExo4DAnticipationDataset(
        samples,
        label_mapping=mapping,
        class_text_embeddings=torch.ones(len(mapping), 1),
        num_classes=len(mapping),
        future_pose_dir=args.train_future_pose_dir,
        future_transition_steps=config.future_transition_steps,
        observation_frames=config.observation_frames,
        model_fps=config.fps,
        source_pose_fps=contract.source_pose_fps,
        min_pose_confidence=config.min_pose_confidence,
    )
    statistics = trajectory_scale_statistics(
        (record for sample in samples for record in _trajectory_records(dataset, sample)),
        beta=args.beta,
        transition_steps=config.future_transition_steps,
        min_pose_confidence=config.min_pose_confidence,
    )
    if statistics["horizon_windows"] != len(samples) * len(REQUIRED_HORIZONS):
        raise RuntimeError("trajectory calibration did not cover all train horizons")
    final_future_sha256, final_future_artifacts = _train_future_artifact_sha256(
        args.train_future_pose_dir, samples
    )
    if (final_future_sha256, final_future_artifacts) != (
        future_sha256,
        future_artifacts,
    ):
        raise RuntimeError("train future pose artifacts changed during calibration")
    return {
        "format_version": 1,
        "stage": "trajectory_scale_calibration",
        "split": "train",
        "method": "constant_last_observed_pose_part_balanced_smooth_l1",
        **statistics,
        "annotations": len(samples),
        "parameters": {
            "beta": args.beta,
            "transition_steps": config.future_transition_steps,
            "observation_frames": config.observation_frames,
            "model_fps": config.fps,
            "source_pose_fps": contract.source_pose_fps,
            "min_pose_confidence": config.min_pose_confidence,
            "routing_joints": len(WHOLEBODY133_ROUTING_JOINTS),
            "horizons": list(REQUIRED_HORIZONS),
            "minimum_future_pose_coverage": 0.99,
        },
        "sources": {
            "train_usable_manifest_sha256": file_sha256(args.train_usable_manifest),
            "train_annotations_sha256": file_sha256(args.train_annotations),
            "takes_sha256": file_sha256(args.takes),
            "mapping_sha256": mapping_sha256,
            "train_future_artifact_tree_sha256": future_sha256,
            "train_future_artifacts": future_artifacts,
            "future_intervals_sha256": identity["intervals_sha256"],
        },
        "future_pose_coverage": coverage,
        "identity_provenance": identity,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure the train-only constant-last trajectory loss scale."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--takes", type=Path, required=True)
    parser.add_argument("--label-mapping", type=Path, required=True)
    parser.add_argument("--train-annotations", type=Path, required=True)
    parser.add_argument("--train-usable-manifest", type=Path, required=True)
    parser.add_argument("--train-tracked-pose-dir", type=Path, required=True)
    parser.add_argument("--train-future-pose-dir", type=Path, required=True)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.expanduser().resolve())
    if not math.isfinite(args.beta) or args.beta <= 0:
        raise ValueError("beta must be finite and positive")
    report = calibrate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
