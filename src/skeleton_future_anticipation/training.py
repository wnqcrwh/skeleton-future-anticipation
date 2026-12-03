from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import random
import socket
import subprocess
import time
import warnings
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Sampler

from .config import EXPERIMENT_VARIANTS, SkeletonFutureConfig
from .ego_exo4d import (
    REQUIRED_HORIZONS,
    CorePreflightContract,
    EgoExo4DAnnotationSample,
    EgoExo4DAnticipationDataset,
    annotation_key,
    build_annotation_groups,
    build_annotation_sample_manifest,
    build_anticipation_windows,
    calibration_manifest_sha256,
    file_sha256,
    interaction_target_key,
    load_action_text_prototypes,
    load_interaction_target_artifact,
    load_keystep_segments,
    load_label_descriptions,
    load_label_mapping,
    load_prototype_metadata,
    load_take_streams,
    load_usable_annotation_manifest,
    summarize_future_pose_coverage,
)
from .losses import SkeletonFutureLoss
from .model import (
    DINOv2Encoder,
    SkeletonFutureAnticipator,
    X3DFeatureEncoder,
    freeze_batchnorm_running_stats,
)
from .spatial import DEFAULT_SPATIAL_FRAME_CONTRACT, SpatialFrameContract

X3D_S_CHECKPOINT_SHA256 = "26b95f1605d49650b54049db40ba3a56e023b86b58c3b3e0e10e0992a9c8682f"


@functools.cache
def _artifact_directory_sha256(path: Path | None) -> str | None:
    """Hash immutable NPZ artifacts and the sidecars that authorize their use."""

    if path is None:
        return None
    files = sorted(
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file()
        and (candidate.suffix == ".npz" or candidate.name.endswith(".npz.json"))
    )
    if not files:
        raise ValueError(f"artifact directory contains no NPZ files: {path}")
    digest = hashlib.sha256()
    for artifact in files:
        digest.update(artifact.relative_to(path).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_sha256(artifact).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def _validate_future_pose_identity_artifacts(
    samples: list[EgoExo4DAnnotationSample],
    directory: Path,
) -> dict[str, Any]:
    """Reject future tracks that were not tied to each frozen causal identity."""

    frozen_core: dict[str, tuple[Path, str]] = {}
    for annotation in samples:
        sample = annotation.horizons[0]
        take_uid = sample.window.segment.take_uid
        if sample.tracked_pose is None or sample.tracked_pose_sha256 is None:
            raise ValueError("future identity QC requires a frozen core pose artifact")
        value = (sample.tracked_pose, sample.tracked_pose_sha256)
        previous = frozen_core.setdefault(take_uid, value)
        if previous != value:
            raise ValueError(f"take has inconsistent core identity artifacts: {take_uid}")

    checked = 0
    interval_hashes: set[str] = set()
    for take_uid, (_core_path, core_sha256) in frozen_core.items():
        artifact = directory / f"{take_uid}.npz"
        if not artifact.is_file():
            continue
        sidecar = artifact.with_suffix(artifact.suffix + ".json")
        if not sidecar.is_file():
            raise ValueError(f"future pose identity sidecar is missing: {sidecar}")
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        identity_qc = metadata.get("identity_anchor_qc")
        records = identity_qc.get("intervals") if isinstance(identity_qc, Mapping) else None
        if (
            metadata.get("artifact_sha256") != file_sha256(artifact)
            or metadata.get("take_uid") != take_uid
            or metadata.get("passed") is not True
            or metadata.get("future_teacher_passed") is not True
            or metadata.get("quality_profile") != "future_teacher_v1"
            or metadata.get("identity_anchor_artifact_sha256") != core_sha256
            or not isinstance(identity_qc, Mapping)
            or identity_qc.get("passed") is not True
            or not isinstance(records, list)
            or not records
            or any(
                not isinstance(record, Mapping)
                or record.get("passed") is not True
                or int(record.get("matched_anchor_frames", 0)) < 5
                or float(record.get("median_bbox_iou", 0.0)) < 0.7
                or float(record.get("median_normalized_pose_distance", math.inf)) > 0.1
                for record in records
            )
        ):
            raise ValueError(f"future pose identity provenance is invalid: {artifact}")
        intervals_sha256 = metadata.get("intervals_sha256")
        if not isinstance(intervals_sha256, str) or len(intervals_sha256) != 64:
            raise ValueError(f"future pose interval provenance is invalid: {artifact}")
        interval_hashes.add(intervals_sha256)
        checked += 1
    if not checked:
        raise ValueError("future pose directory contains no identity-anchored artifacts")
    if len(interval_hashes) != 1:
        raise ValueError("future pose artifacts were produced from different interval plans")
    return {
        "identity_anchored_artifacts": checked,
        "intervals_sha256": next(iter(interval_hashes)),
    }


def select_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def backbone_requirements(experiment_variant: str) -> tuple[bool, bool]:
    if experiment_variant not in EXPERIMENT_VARIANTS:
        raise ValueError(f"unknown experiment variant: {experiment_variant}")
    needs_dinov2 = experiment_variant not in {"rgb-only", "skeleton-only"}
    needs_x3d = experiment_variant != "skeleton-only"
    return needs_dinov2, needs_x3d


def deterministic_seed(base_seed: int, epoch: int, rank: int, purpose: str) -> int:
    """Stable domain-separated seed; never relies on Python's randomized hash."""

    domains = {"sampler": 0x51A7, "model_rng": 0xB0D1}
    if purpose not in domains or min(base_seed, epoch, rank) < 0:
        raise ValueError("seed inputs and purpose are invalid")
    return (base_seed + 1_000_003 * epoch + 9_176 * rank + domains[purpose]) % (2**63 - 1)


class EpochWeightedAnnotationSampler(Sampler[int]):
    def __init__(
        self,
        annotation_weights: torch.Tensor,
        num_samples_per_rank: int,
        base_seed: int,
        global_rank: int,
        world_size: int,
    ) -> None:
        if (
            annotation_weights.ndim != 1
            or not annotation_weights.numel()
            or not torch.isfinite(annotation_weights).all()
            or (annotation_weights <= 0).any()
        ):
            raise ValueError("annotation_weights must be a positive finite vector")
        if (
            num_samples_per_rank < 1
            or global_rank < 0
            or world_size < 1
            or global_rank >= world_size
        ):
            raise ValueError("sampler rank and sample count are invalid")
        self.weights = annotation_weights.to(torch.float64).cpu()
        self.num_samples = num_samples_per_rank
        self.base_seed = base_seed
        self.rank = global_rank
        self.world_size = world_size
        self.epoch = 0
        self.last_indices: list[int] = []

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(
            deterministic_seed(self.base_seed, self.epoch, self.rank, "sampler")
        )
        self.last_indices = torch.multinomial(
            self.weights,
            self.num_samples,
            replacement=True,
            generator=generator,
        ).tolist()
        return iter(self.last_indices)

    def __len__(self) -> int:
        return self.num_samples


class NaturalDistributedAnnotationSampler(Sampler[int]):
    """One deterministic global permutation with equal, non-padding rank partitions."""

    def __init__(
        self,
        length: int,
        annotations_per_gpu: int,
        base_seed: int,
        global_rank: int,
        world_size: int,
    ) -> None:
        if (
            length < 0
            or annotations_per_gpu < 1
            or base_seed < 0
            or global_rank < 0
            or world_size < 1
            or global_rank >= world_size
        ):
            raise ValueError("natural sampler arguments are invalid")
        # DDP requires every rank to execute the same number of optimizer steps,
        # but the final per-rank batch may be partial.  Truncate only the samples
        # that cannot be partitioned evenly across ranks; on one GPU this keeps
        # the complete natural epoch, matching the historical Static baseline.
        self.usable_length = length - length % world_size
        self.num_samples = self.usable_length // world_size
        self.length = length
        self.base_seed = base_seed
        self.rank = global_rank
        self.world_size = world_size
        self.epoch = 0
        self.last_indices: list[int] = []

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(
            deterministic_seed(self.base_seed, self.epoch, 0, "sampler")
        )
        permutation = torch.randperm(self.length, generator=generator)[: self.usable_length]
        self.last_indices = permutation[self.rank :: self.world_size].tolist()
        return iter(self.last_indices)

    def __len__(self) -> int:
        return self.num_samples


class StridedDistributedSampler(Sampler[int]):
    """Natural non-padding validation partition."""

    def __init__(self, length: int, rank: int, world_size: int) -> None:
        if length < 0 or rank < 0 or world_size < 1 or rank >= world_size:
            raise ValueError("validation partition arguments are invalid")
        self.indices = range(rank, length, world_size)

    def __iter__(self):
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


@dataclass(frozen=True)
class DistributedContext:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    initialized_here: bool

    @property
    def is_rank0(self) -> bool:
        return self.rank == 0


def initialize_distributed(device_name: str) -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    initialized_here = False
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() and device_name != "cpu" else "gloo"
        dist.init_process_group(backend=backend)
        initialized_here = True
    if world_size > 1 and torch.cuda.is_available() and device_name != "cpu":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = select_device(device_name)
    return DistributedContext(rank, local_rank, world_size, device, initialized_here)


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=device.type == "cuda")
        if isinstance(value, torch.Tensor)
        else value
        for key, value in batch.items()
    }


def _class_counts(label_ids: list[int], num_classes: int) -> torch.Tensor:
    labels = torch.tensor(label_ids, dtype=torch.long)
    if (
        labels.ndim != 1
        or num_classes < 1
        or (labels.numel() and (int(labels.min()) < 0 or int(labels.max()) >= num_classes))
    ):
        raise ValueError("class labels must be one-dimensional and inside the mapping")
    return torch.bincount(labels, minlength=num_classes)


def _sqrt_inverse_frequency_weights(label_ids: list[int], num_classes: int) -> torch.Tensor:
    labels = torch.tensor(label_ids, dtype=torch.long)
    counts = _class_counts(label_ids, num_classes)
    if not labels.numel():
        raise ValueError("balanced sampling requires at least one training sample")
    return counts.index_select(0, labels).to(torch.float64).rsqrt()


def _validate_train_class_coverage(
    mapping: dict[int, int],
    class_counts: torch.Tensor,
    *,
    min_count: int = 1,
    smoke_run: bool,
) -> list[int]:
    if min_count < 1:
        raise ValueError("minimum class count must be positive")
    missing_label_ids = set((class_counts < min_count).nonzero(as_tuple=False).flatten().tolist())
    missing_step_ids = sorted(
        step_id for step_id, label_id in mapping.items() if label_id in missing_label_ids
    )
    if missing_step_ids and not smoke_run:
        missing = ", ".join(str(step_id) for step_id in missing_step_ids)
        raise ValueError(
            f"{len(missing_step_ids)} mapped classes have fewer than {min_count} frozen "
            f"training annotations; step_unique_id values: {missing}"
        )
    if missing_step_ids:
        present_classes = int((class_counts > 0).sum())
        qualifying_classes = len(mapping) - len(missing_step_ids)
        warnings.warn(
            f"smoke subset contains {present_classes} of {len(mapping)} mapped classes; "
            f"{qualifying_classes} meet the formal minimum of {min_count} annotations "
            "inside this intentionally limited subset",
            stacklevel=2,
        )
    return missing_step_ids


def _validate_val_class_coverage(
    mapping: dict[int, int], class_counts: torch.Tensor, *, smoke_run: bool
) -> list[int]:
    missing_label_ids = set((class_counts == 0).nonzero(as_tuple=False).flatten().tolist())
    missing_step_ids = sorted(
        step_id for step_id, label_id in mapping.items() if label_id in missing_label_ids
    )
    if missing_step_ids and not smoke_run:
        missing = ", ".join(str(step_id) for step_id in missing_step_ids)
        raise ValueError(
            f"{len(missing_step_ids)} mapped classes have no frozen validation annotations; "
            f"step_unique_id values: {missing}"
        )
    return missing_step_ids


def _validate_split_take_disjoint(train_samples, val_samples) -> list[str]:
    train_takes = {sample.group.segment.take_uid for sample in train_samples}
    val_takes = {sample.group.segment.take_uid for sample in val_samples}
    overlap = sorted(train_takes & val_takes)
    if overlap:
        raise ValueError(f"train/validation take leakage detected: {', '.join(overlap)}")
    return overlap


def _validate_prototype_collisions(
    prototypes: torch.Tensor,
    mapping: dict[int, int],
    descriptions: dict[int, tuple[str, ...]],
    *,
    tolerance: float = 1e-6,
) -> None:
    similarity = prototypes @ prototypes.transpose(0, 1)
    collisions = (torch.triu(similarity, diagonal=1) >= 1 - tolerance).nonzero().tolist()
    if not collisions:
        return
    label_to_step = {label_id: step_id for step_id, label_id in mapping.items()}
    details = [
        (
            left,
            right,
            label_to_step[left],
            label_to_step[right],
            descriptions.get(left, ("unknown",))[0],
            descriptions.get(right, ("unknown",))[0],
        )
        for left, right in collisions
    ]
    raise ValueError(f"exact text-prototype collisions make classes indistinguishable: {details}")


def _forward_loss(
    model: SkeletonFutureAnticipator,
    criterion: SkeletonFutureLoss,
    batch: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    model_args = (batch["exo_video"], batch["tracked_pose"], batch["horizon"])
    outputs = (
        model(*model_args, scene_patch_valid=batch["scene_patch_valid"])
        if "scene_patch_valid" in batch
        else model(*model_args)
    )
    losses = criterion(
        outputs,
        batch["target"],
        interaction_object_mask=batch.get("interaction_object_mask"),
        interaction_object_valid=batch.get("interaction_object_valid"),
        interaction_object_confidence=batch.get("interaction_object_confidence"),
        future_pose2d_target=batch.get("future_pose2d_target"),
        future_pose2d_valid=batch.get("future_pose2d_valid"),
    )
    return outputs, losses


def _make_progress_callback(
    *,
    phase: str,
    epoch: int,
    epochs: int,
    total_batches: int,
    remaining_after_phase_batches: int,
    is_rank0: bool,
    every_batches: int = 10,
    metrics_every_batches: int = 10,
) -> Callable[[int, dict[str, float]], None] | None:
    """Emit sparse machine-readable progress without slowing the training loop."""

    if not is_rank0:
        return None
    if (
        total_batches < 1
        or remaining_after_phase_batches < 0
        or min(every_batches, metrics_every_batches) < 1
    ):
        raise ValueError("progress batch counts and interval must be positive")
    started = time.perf_counter()
    print(
        json.dumps(
            {
                "event": "phase_start",
                "phase": phase,
                "epoch": epoch + 1,
                "epochs": epochs,
                "total_batches": total_batches,
            }
        ),
        flush=True,
    )

    def report(completed_batches: int, running_metrics: dict[str, float]) -> None:
        if (
            completed_batches != 1
            and completed_batches != total_batches
            and completed_batches % every_batches
        ):
            return
        elapsed = time.perf_counter() - started
        seconds_per_batch = elapsed / completed_batches
        remaining_batches = total_batches - completed_batches + remaining_after_phase_batches
        eta_seconds = seconds_per_batch * remaining_batches
        record = {
            "event": "batch_progress",
            "phase": phase,
            "epoch": epoch + 1,
            "epochs": epochs,
            "completed_batches": completed_batches,
            "total_batches": total_batches,
            "elapsed_seconds": elapsed,
            "seconds_per_batch": seconds_per_batch,
            "eta_seconds": eta_seconds,
            "estimated_completion_unix": time.time() + eta_seconds,
        }
        if completed_batches == total_batches or not completed_batches % metrics_every_batches:
            record.update(running_metrics)
        print(json.dumps(record), flush=True)

    return report


def run_epoch(
    model: torch.nn.Module,
    criterion: SkeletonFutureLoss,
    loader: DataLoader,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float = 1.0,
    max_batches: int | None = None,
    autocast_dtype: torch.dtype | None = None,
    batch_end_callback: Callable[[int, dict[str, float]], None] | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    base_model = model.module if isinstance(model, DDP) else model
    if training and hasattr(base_model, "local_video_encoder"):
        freeze_batchnorm_running_stats(base_model.local_video_encoder)
    criterion.train(training)
    loss_sums: defaultdict[str, float] = defaultdict(float)
    annotations = examples = top1 = top5 = 0
    class_total = torch.zeros(base_model.config.num_classes, dtype=torch.long, device=device)
    class_correct = torch.zeros_like(class_total)
    horizon_total = torch.zeros(4, dtype=torch.long, device=device)
    horizon_top1 = torch.zeros_like(horizon_total)
    horizon_top5 = torch.zeros_like(horizon_total)
    horizon_class_total = torch.zeros(
        4, base_model.config.num_classes, dtype=torch.long, device=device
    )
    horizon_class_correct = torch.zeros_like(horizon_class_total)
    started = time.perf_counter()

    for batch_index, raw_batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        batch = move_batch_to_device(raw_batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ):
                outputs, losses = _forward_loss(model, criterion, batch)
            if training:
                losses["loss"].backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

        annotation_targets = batch["target"]
        annotations += annotation_targets.shape[0]
        logits = outputs["logits"]
        if logits.ndim == 3:
            batch_size, num_horizons = logits.shape[:2]
            targets = annotation_targets[:, None].expand(-1, num_horizons).reshape(-1)
            flat_logits = logits.flatten(0, 1)
        else:
            batch_size, num_horizons = annotation_targets.shape[0], 1
            targets = annotation_targets
            flat_logits = logits
        predictions = flat_logits.argmax(dim=-1)
        top_ids = flat_logits.topk(min(5, flat_logits.shape[-1]), dim=-1).indices
        correct = predictions == targets
        examples += targets.numel()
        top1 += int(correct.sum())
        top5 += int((top_ids == targets[:, None]).any(dim=-1).sum())
        class_total += torch.bincount(targets.detach(), minlength=base_model.config.num_classes)
        class_correct += torch.bincount(
            targets[correct].detach(), minlength=base_model.config.num_classes
        )
        if num_horizons == 4:
            shaped_correct = correct.reshape(batch_size, 4)
            shaped_top5 = (top_ids == targets[:, None]).any(dim=-1).reshape(batch_size, 4)
            expanded_targets = targets.reshape(batch_size, 4)
            for index in range(4):
                horizon_total[index] += batch_size
                horizon_top1[index] += shaped_correct[:, index].sum()
                horizon_top5[index] += shaped_top5[:, index].sum()
                horizon_class_total[index] += torch.bincount(
                    expanded_targets[:, index], minlength=base_model.config.num_classes
                )
                horizon_class_correct[index] += torch.bincount(
                    expanded_targets[:, index][shaped_correct[:, index]],
                    minlength=base_model.config.num_classes,
                )
        for name, value in losses.items():
            if value.ndim == 0:
                scale = 1 if name.endswith(("_sum", "_count")) else batch_size
                loss_sums[name] += float(value.detach()) * scale
        if batch_end_callback is not None:
            running = {
                "running_loss": loss_sums["loss"] / annotations,
                "running_top1": top1 / examples,
                "running_top5": top5 / examples,
            }
            for name in (
                "dynamic_route_gate",
                "dynamic_semantic_gate",
                "dynamic_semantic_residual_norm",
                "dynamic_semantic_effect_norm",
            ):
                if name in loss_sums:
                    running[f"running_{name}"] = loss_sums[name] / annotations
            batch_end_callback(
                batch_index + 1,
                running,
            )

    counts = torch.tensor([annotations, examples, top1, top5], device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(counts)
        dist.all_reduce(class_total)
        dist.all_reduce(class_correct)
        dist.all_reduce(horizon_total)
        dist.all_reduce(horizon_top1)
        dist.all_reduce(horizon_top5)
        dist.all_reduce(horizon_class_total)
        dist.all_reduce(horizon_class_correct)
    annotations, examples, top1, top5 = counts.tolist()
    if examples == 0:
        raise ValueError("the DataLoader produced no batches")
    present = class_total > 0
    if dist.is_initialized():
        gathered_names: list[list[str] | None] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered_names, sorted(loss_sums))
        names = sorted({name for rank_names in gathered_names for name in (rank_names or [])})
        values = torch.tensor([loss_sums.get(name, 0.0) for name in names], device=device)
        dist.all_reduce(values)
        loss_sums = defaultdict(float, dict(zip(names, values.tolist(), strict=True)))
    metrics = {
        name: value if name.endswith(("_sum", "_count")) else value / annotations
        for name, value in loss_sums.items()
    }
    raw_prefixes = {name[: -len("_sum")] for name in loss_sums if name.endswith("_sum")} & {
        name[: -len("_count")] for name in loss_sums if name.endswith("_count")
    }
    for prefix in raw_prefixes:
        metrics[prefix] = loss_sums[f"{prefix}_sum"] / max(loss_sums[f"{prefix}_count"], 1)
    metrics.update(
        {
            "top1": top1 / examples,
            "top5": top5 / examples,
            "mean_recall": float((class_correct[present] / class_total[present]).float().mean()),
            "examples": float(examples),
            "annotations": float(annotations),
            "seconds": time.perf_counter() - started,
        }
    )
    if horizon_total.any():
        for index, horizon in enumerate(REQUIRED_HORIZONS):
            present_h = horizon_class_total[index] > 0
            metrics[f"top1@{horizon:g}"] = float(horizon_top1[index] / horizon_total[index])
            metrics[f"top5@{horizon:g}"] = float(horizon_top5[index] / horizon_total[index])
            metrics[f"mean_recall@{horizon:g}"] = float(
                (horizon_class_correct[index, present_h] / horizon_class_total[index, present_h])
                .float()
                .mean()
            )
    return metrics


def _build_samples_from_manifest(
    manifest_path: Path,
    annotations: Path,
    mapping_path: Path,
    mapping: dict[int, int],
    takes_path: Path,
    streams: dict,
    *,
    split: str,
    contract: CorePreflightContract,
    data_root: Path,
    tracked_pose_dir: Path,
    limit: int | None,
    expected_calibration_manifest_sha256: str | None = None,
) -> list:
    """Materialize exactly the frozen identities; never silently reselect samples."""

    metadata, entries = load_usable_annotation_manifest(
        manifest_path,
        expected_split=split,
        expected_mapping_sha256=file_sha256(mapping_path),
        expected_annotations_sha256=file_sha256(annotations),
        expected_takes_sha256=file_sha256(takes_path),
        expected_calibration_manifest_sha256=expected_calibration_manifest_sha256,
        expected_contract=contract,
        expected_spatial_contract=DEFAULT_SPATIAL_FRAME_CONTRACT,
    )
    if any(
        entry.tracked_pose_path is None
        or entry.pose_track_key is None
        or entry.tracked_pose_sha256 is None
        for entry in entries
    ):
        raise ValueError(f"{split} manifest must freeze a WholeBody133 track for every item")
    segments = load_keystep_segments(annotations, label_mapping=mapping, skip_invalid=True)
    groups = build_annotation_groups(
        build_anticipation_windows(
            segments,
            observation_seconds=contract.observation_frames / contract.model_fps,
            horizons=contract.required_horizons,
        )
    )
    materialized = build_annotation_sample_manifest(
        groups,
        streams,
        data_root=data_root,
    )
    by_key = {annotation_key(item.group.segment): item for item in materialized}
    tracked_pose_sha256 = functools.cache(file_sha256)
    selected = []
    for entry in entries:
        item = by_key.get(entry.annotation_key)
        if item is None:
            raise ValueError(
                f"{split} manifest annotation cannot materialize: {entry.annotation_key}"
            )
        segment = item.group.segment
        if (
            segment.take_uid != entry.take_uid
            or segment.step_unique_id != entry.step_unique_id
            or segment.target_id != entry.label_id
        ):
            raise ValueError(f"{split} manifest entry does not match the source annotation")
        relative_pose = Path(entry.tracked_pose_path or "")
        tracked_pose = tracked_pose_dir / relative_pose
        if not tracked_pose.is_file():
            raise ValueError(f"{split} external pose is unavailable: {tracked_pose}")
        if tracked_pose_sha256(tracked_pose) != entry.tracked_pose_sha256:
            raise ValueError(f"{split} external pose provenance has drifted")
        item = replace(
            item,
            horizons=tuple(
                replace(
                    sample,
                    tracked_pose=tracked_pose,
                    pose_track_key=entry.pose_track_key,
                    tracked_pose_sha256=entry.tracked_pose_sha256,
                )
                for sample in item.horizons
            ),
        )
        missing_video = next(
            (sample.exo_video for sample in item.horizons if not sample.exo_video.is_file()), None
        )
        if missing_video is not None:
            raise ValueError(f"{split} manifest video is unavailable: {missing_video}")
        for sample in item.horizons:
            if sample.exo_calibration is None or not sample.exo_calibration.is_file():
                raise ValueError(
                    f"{split} manifest calibration is unavailable: {sample.exo_calibration}"
                )
        selected.append(item)
    current_calibration_hash = calibration_manifest_sha256(selected)
    if metadata["calibration_manifest_sha256"] != current_calibration_hash:
        raise ValueError(f"{split} manifest calibration provenance has drifted")
    if limit is not None:
        selected = selected[:limit]
    return selected


def _load_targets(path: Path | None) -> tuple[dict | None, dict[str, Any] | None]:
    if path is None:
        return None, None
    return load_interaction_target_artifact(path)


def _validate_target_metadata(
    metadata: dict[str, Any] | None,
    *,
    mapping_sha256: str,
    annotations_sha256: str,
    takes_sha256: str,
    usable_manifest_sha256: str,
    calibration_manifest_sha256: str,
    contract: CorePreflightContract,
    config: SkeletonFutureConfig,
    horizons: tuple[float, ...],
    split: str,
    display_name: str,
) -> None:
    if metadata is None:
        return
    expected = {
        "mapping_sha256": mapping_sha256,
        "annotations_sha256": annotations_sha256,
        "takes_sha256": takes_sha256,
        "usable_manifest_sha256": usable_manifest_sha256,
        "calibration_manifest_sha256": calibration_manifest_sha256,
        "preflight_contract": contract.to_dict(),
        "spatial_frame_contract": DEFAULT_SPATIAL_FRAME_CONTRACT.to_dict(),
        "split": split,
        "observation_frames": config.observation_frames,
        "model_fps": float(config.fps),
        "scout_frames": config.scout_frames,
        "patch_size": 14,
        "horizons": [float(value) for value in horizons],
    }
    mismatched = [key for key, value in expected.items() if metadata.get(key) != value]
    if mismatched:
        raise ValueError(
            f"{display_name} interaction-target metadata differs for: {', '.join(mismatched)}"
        )


def _validate_resume_arguments(checkpoint: dict[str, Any], current: dict[str, Any]) -> None:
    previous = checkpoint.get("arguments")
    if not isinstance(previous, dict):
        raise TypeError("checkpoint has no reproducible argument record")
    legacy_defaults = {
        "static_routing_warmup_epochs": 0,
        "dynamic_routing_ramp_epochs": 0,
        "trajectory_weight": 0.0,
        "trajectory_beta": 0.05,
        "trajectory_scale": 0.0758,
        "transition_weight": 0.0,
        "transition_motion_threshold": 0.15,
        "train_future_pose_sha256": None,
        "val_future_pose_sha256": None,
        "min_future_pose_frame_coverage": 0.99,
        "static_transfer_lr": 3e-4,
        "future_branch_weight": 0.5,
    }
    previous = {**legacy_defaults, **previous}
    current = {**legacy_defaults, **current}
    for arguments in (previous, current):
        if "horizons" in arguments:
            arguments["horizons"] = tuple(float(value) for value in arguments["horizons"])
    invariant_keys = (
        "label_mapping_sha256",
        "prototype_sha256",
        "spatial_frame_contract",
        "train_interaction_targets_sha256",
        "val_interaction_targets_sha256",
        "horizons",
        "source_pose_fps",
        "min_observation_frame_coverage",
        "min_observation_joint_coverage",
        "min_root_coverage",
        "min_median_confidence",
        "min_active_hand_coverage",
        "max_missing_frame_gap",
        "epochs",
        "lr",
        "x3d_lr",
        "freeze_x3d_epochs",
        "weight_decay",
        "grad_clip",
        "grounding_weight",
        "trajectory_weight",
        "trajectory_beta",
        "trajectory_scale",
        "transition_weight",
        "transition_motion_threshold",
        "min_future_pose_frame_coverage",
        "train_future_pose_sha256",
        "val_future_pose_sha256",
        "static_routing_warmup_epochs",
        "dynamic_routing_ramp_epochs",
        "train_sampling",
        "dinov2_repo",
        "dinov2_model",
        "dinov2_source",
        "dinov2_revision",
        "x3d_checkpoint_sha256",
        "precision",
        "experiment_variant",
        "train_calibration_manifest_sha256",
        "val_calibration_manifest_sha256",
        "world_size",
        "annotations_per_gpu",
        "limit_train_samples",
        "limit_val_samples",
        "max_batches",
        "optimizer_updates_per_epoch",
        "sampling_unit",
        "base_seed",
        "required_horizons",
        "ddp",
        "execution_mode",
        "train_usable_manifest_sha256",
        "val_usable_manifest_sha256",
        "preflight_contract",
        "seed",
    )
    if previous.get("experiment_variant") == "full" or current.get("experiment_variant") == "full":
        invariant_keys += ("static_transfer_lr", "future_branch_weight")
    mismatched = [key for key in invariant_keys if previous.get(key) != current.get(key)]
    if mismatched:
        raise ValueError(f"checkpoint training contract differs for: {', '.join(mismatched)}")


def _validate_static_to_full_transfer(checkpoint: dict[str, Any], current: dict[str, Any]) -> None:
    previous = checkpoint.get("arguments")
    if not isinstance(previous, dict):
        raise TypeError("checkpoint has no reproducible argument record")
    if previous.get("experiment_variant") != "static-routing":
        raise ValueError("static-to-full transfer requires a static-routing checkpoint")
    if current.get("experiment_variant") != "full":
        raise ValueError("static-to-full transfer requires the full variant")
    if int(checkpoint.get("epoch", -1)) < 0 or checkpoint.get("progress") is not None:
        raise ValueError("static-to-full transfer requires a completed epoch checkpoint")
    invariant_keys = (
        "label_mapping_sha256",
        "prototype_sha256",
        "spatial_frame_contract",
        "horizons",
        "source_pose_fps",
        "min_observation_frame_coverage",
        "min_observation_joint_coverage",
        "min_root_coverage",
        "min_median_confidence",
        "min_active_hand_coverage",
        "max_missing_frame_gap",
        "dinov2_model",
        "dinov2_source",
        "dinov2_revision",
        "x3d_checkpoint_sha256",
        "train_calibration_manifest_sha256",
        "val_calibration_manifest_sha256",
        "train_usable_manifest_sha256",
        "val_usable_manifest_sha256",
        "preflight_contract",
        "required_horizons",
    )
    previous = dict(previous)
    current = dict(current)
    for arguments in (previous, current):
        if "horizons" in arguments:
            arguments["horizons"] = tuple(float(value) for value in arguments["horizons"])
    mismatched = [key for key in invariant_keys if previous.get(key) != current.get(key)]
    if mismatched:
        raise ValueError(
            f"static checkpoint data/model contract differs for: {', '.join(mismatched)}"
        )


_STATIC_TRANSFER_PREFIXES = (
    "scene_encoder.",
    "local_video_encoder.",
    "skeleton_encoder.",
    "future_predictor.",
    "object_router.",
    "horizon_embedding.",
    "fusion.",
    "semantic_projector.",
    "routed_semantic_projector.",
)


def _load_static_to_full_weights(
    model: SkeletonFutureAnticipator, checkpoint_state: Mapping[str, torch.Tensor]
) -> tuple[str, ...]:
    """Load only parameters proven to have trained in the static checkpoint."""

    target_state = model.state_dict()

    def transferable(name: str) -> bool:
        return name == "class_text_embeddings" or name.startswith(_STATIC_TRANSFER_PREFIXES)

    expected = {name for name in target_state if transferable(name)}
    missing = sorted(expected - checkpoint_state.keys())
    if missing:
        raise ValueError(f"static checkpoint is missing transferable tensors: {missing}")
    incompatible = sorted(
        name
        for name in expected
        if not isinstance(checkpoint_state[name], torch.Tensor)
        or checkpoint_state[name].shape != target_state[name].shape
        or checkpoint_state[name].dtype != target_state[name].dtype
    )
    if incompatible:
        raise ValueError(f"static checkpoint tensor contracts differ for: {incompatible}")
    transferred = {name: checkpoint_state[name] for name in sorted(expected)}
    result = model.load_state_dict(transferred, strict=False)
    if result.unexpected_keys or set(result.missing_keys) != set(target_state) - expected:
        raise RuntimeError("static-to-full selective state load violated its allowlist")
    return tuple(sorted(transferred))


def _save_checkpoint(
    path: Path,
    *,
    epoch: int,
    model: SkeletonFutureAnticipator,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    best_top1: float,
    arguments: dict[str, Any],
    progress: dict[str, int] | None = None,
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_top1": best_top1,
            "arguments": arguments,
            "progress": progress,
            "torch_rng_state": torch.get_rng_state(),
            "python_random_state": random.getstate(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "mps_rng_state": (
                torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
            ),
        },
        temporary,
    )
    temporary.replace(path)


def _persist_step_checkpoint(
    output_dir: Path,
    batch_in_epoch: int,
    *,
    is_rank0: bool,
    epoch: int,
    every_batches: int,
    model: SkeletonFutureAnticipator,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    best_top1: float,
    arguments: dict[str, Any],
) -> None:
    """Atomically roll the latest checkpoint during a long epoch."""

    if not is_rank0 or every_batches == 0 or batch_in_epoch % every_batches:
        return
    _save_checkpoint(
        output_dir / "latest.pt",
        epoch=epoch - 1,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        best_top1=best_top1,
        arguments=arguments,
        progress={"partial_epoch": epoch, "batches_completed": batch_in_epoch},
    )
    print(
        json.dumps(
            {
                "event": "step_checkpoint",
                "epoch": epoch,
                "batches_completed": batch_in_epoch,
                "path": str(output_dir / "latest.pt"),
            }
        ),
        flush=True,
    )


def _validate_epoch_metrics_not_present(path: Path, epoch: int) -> None:
    """Fail without writing when an epoch is already logged."""

    if path.is_file():
        with path.open(encoding="utf-8") as file:
            for line in file:
                if line.strip() and json.loads(line).get("epoch") == epoch:
                    raise ValueError(f"metrics.jsonl already contains epoch {epoch}")


def _append_epoch_metrics(path: Path, result: dict[str, Any]) -> None:
    """Append one completed epoch and flush it immediately."""

    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(result, ensure_ascii=False) + "\n")
        file.flush()


def _persist_epoch_outputs(
    output_dir: Path,
    *,
    is_rank0: bool,
    epoch: int,
    model: SkeletonFutureAnticipator,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    best_top1: float,
    arguments: dict[str, Any],
    is_best: bool,
    result: dict[str, Any],
) -> None:
    """Persist full checkpoints and structured metrics for one completed epoch."""

    if not is_rank0:
        return
    metrics_path = output_dir / "metrics.jsonl"
    _validate_epoch_metrics_not_present(metrics_path, epoch)
    checkpoint = {
        "epoch": epoch,
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "best_top1": best_top1,
        "arguments": arguments,
    }
    _save_checkpoint(output_dir / "latest.pt", **checkpoint)
    if is_best:
        _save_checkpoint(output_dir / "best.pt", **checkpoint)
    completed_epoch = epoch + 1
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    _save_checkpoint(checkpoint_dir / f"epoch_{completed_epoch:03d}.pt", **checkpoint)
    _append_epoch_metrics(metrics_path, result)
    print(json.dumps(result, ensure_ascii=False))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    data_root = os.environ.get("EGOEXO_DATA_ROOT")
    runs_dir = Path(os.environ.get("SFA_RUNS_DIR", "runs"))
    dinov2_revision = os.environ.get("DINOV2_REVISION")
    parser = argparse.ArgumentParser(description="Train the Ego-Exo4D anticipation model")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(data_root) if data_root else None,
        required=data_root is None,
    )
    parser.add_argument("--takes", type=Path, required=True)
    parser.add_argument("--label-mapping", type=Path, required=True)
    parser.add_argument("--train-annotations", type=Path, required=True)
    parser.add_argument("--val-annotations", type=Path, required=True)
    parser.add_argument("--train-usable-manifest", type=Path, required=True)
    parser.add_argument("--val-usable-manifest", type=Path, required=True)
    parser.add_argument("--train-tracked-pose-dir", type=Path, required=True)
    parser.add_argument("--val-tracked-pose-dir", type=Path, required=True)
    parser.add_argument("--train-future-pose-dir", type=Path)
    parser.add_argument("--val-future-pose-dir", type=Path)
    parser.add_argument("--prototypes", type=Path, required=True)
    parser.add_argument("--train-interaction-targets", type=Path)
    parser.add_argument("--val-interaction-targets", type=Path)
    parser.add_argument("--output-dir", type=Path, default=runs_dir / "default")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--transfer-static-to-full", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--evaluation-routing-alpha", type=float)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--ddp", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--annotations-per-gpu", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--static-transfer-lr", type=float, default=3e-5)
    parser.add_argument("--x3d-lr", type=float, default=3e-5)
    parser.add_argument("--freeze-x3d-epochs", type=int, default=3)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    parser.add_argument(
        "--experiment-variant",
        choices=EXPERIMENT_VARIANTS,
        default="full",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--grounding-weight", type=float, default=0.0)
    parser.add_argument("--future-branch-weight", type=float, default=0.1)
    parser.add_argument("--trajectory-weight", type=float, default=0.0)
    parser.add_argument("--trajectory-beta", type=float, default=0.05)
    parser.add_argument("--trajectory-scale", type=float, default=0.0758)
    parser.add_argument("--transition-weight", type=float, default=0.1)
    parser.add_argument("--transition-motion-threshold", type=float, default=0.15)
    parser.add_argument("--min-future-pose-frame-coverage", type=float, default=0.99)
    parser.add_argument("--static-routing-warmup-epochs", type=int, default=0)
    parser.add_argument("--dynamic-routing-ramp-epochs", type=int, default=0)
    parser.add_argument("--source-pose-fps", type=float, default=15.0)
    parser.add_argument("--min-observation-frame-coverage", type=float, default=0.9)
    parser.add_argument("--min-observation-joint-coverage", type=float, default=0.5)
    parser.add_argument("--min-root-coverage", type=float, default=0.5)
    parser.add_argument("--min-median-confidence", type=float, default=0.3)
    parser.add_argument("--min-active-hand-coverage", type=float, default=0.1)
    parser.add_argument("--max-missing-frame-gap", type=int, default=6)
    parser.add_argument("--horizons", type=float, nargs="+", default=(0.5, 1.0, 2.0, 4.0))
    parser.add_argument("--limit-train-samples", type=int)
    parser.add_argument("--limit-val-samples", type=int)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--checkpoint-every-batches", type=int, default=100)
    parser.add_argument(
        "--train-sampling",
        choices=("sqrt-balanced", "natural"),
        default="sqrt-balanced",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dinov2-repo", default="facebookresearch/dinov2")
    parser.add_argument("--dinov2-model", default="dinov2_vits14")
    parser.add_argument("--dinov2-source", choices=("github", "local"), default="github")
    parser.add_argument(
        "--dinov2-revision",
        default=dinov2_revision,
    )
    return parser.parse_args(argv)


def _resolve_pinned_dinov2_repo(repo: str, source: str, revision: str) -> str:
    normalized_revision = revision.strip().lower()
    if len(normalized_revision) != 40 or any(
        character not in "0123456789abcdef" for character in normalized_revision
    ):
        raise ValueError("dinov2 revision must be a full 40-character Git commit")
    if source == "github":
        return f"{repo}:{normalized_revision}"
    if source != "local":
        raise ValueError("dinov2 source must be github or local")
    try:
        local_revision = (
            subprocess.run(
                ["git", "-C", repo, "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            )
            .stdout.strip()
            .lower()
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("local DINOv2 repository must expose a Git commit") from error
    if local_revision != normalized_revision:
        raise ValueError("local DINOv2 repository commit differs from --dinov2-revision")
    return repo


def _verify_x3d_s_checkpoint() -> str:
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / "X3D_S.pyth"
    if not checkpoint.is_file():
        raise ValueError(f"official X3D-S checkpoint is unavailable: {checkpoint}")
    digest = file_sha256(checkpoint)
    if digest != X3D_S_CHECKPOINT_SHA256:
        raise ValueError("official X3D-S checkpoint hash differs from the frozen training contract")
    return digest


def _resolve_autocast_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    if precision == "fp32":
        return None
    if precision != "bf16":
        raise ValueError("precision must be fp32 or bf16")
    if device.type == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise ValueError("bf16 training requires a CUDA device with BF16 support")
        return torch.bfloat16
    if device.type == "cpu":
        return torch.bfloat16
    raise ValueError("bf16 training is supported only on CUDA or CPU")


def _wrap_distributed_model(
    model: SkeletonFutureAnticipator,
    distributed: DistributedContext,
) -> torch.nn.Module:
    if distributed.world_size == 1:
        return model
    return DDP(
        model,
        device_ids=[distributed.local_rank] if distributed.device.type == "cuda" else None,
        find_unused_parameters=model.config.experiment_variant != "full",
    )


def _set_x3d_trainable(
    model: torch.nn.Module,
    trainable: bool,
    distributed: DistributedContext,
) -> torch.nn.Module:
    base_model = model.module if isinstance(model, DDP) else model
    encoder = base_model.local_video_encoder
    backbone = getattr(encoder, "backbone", encoder)
    parameters = tuple(backbone.parameters())
    if all(parameter.requires_grad == trainable for parameter in parameters):
        return model
    was_distributed = isinstance(model, DDP)
    if was_distributed and dist.is_initialized():
        dist.barrier()
    backbone.requires_grad_(trainable)
    if was_distributed:
        return _wrap_distributed_model(base_model, distributed)
    return base_model


def _x3d_optimizer_parameters(
    model: SkeletonFutureAnticipator,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    encoder = model.local_video_encoder
    projection = list(getattr(encoder, "output_projection", torch.nn.Identity()).parameters())
    projection_ids = {id(parameter) for parameter in projection}
    backbone = [
        parameter for parameter in encoder.parameters() if id(parameter) not in projection_ids
    ]
    local_ids = {id(parameter) for parameter in encoder.parameters()}
    main = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in local_ids
    ]
    return main + projection, backbone


def _full_optimizer_parameters(
    model: SkeletonFutureAnticipator,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Partition Full parameters into new, transferred, and X3D-backbone groups."""

    encoder = model.local_video_encoder
    projection_ids = {
        id(parameter)
        for parameter in getattr(encoder, "output_projection", torch.nn.Identity()).parameters()
    }
    x3d_parameters = [
        parameter
        for parameter in encoder.parameters()
        if parameter.requires_grad and id(parameter) not in projection_ids
    ]
    x3d_ids = {id(parameter) for parameter in x3d_parameters}
    static_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and id(parameter) not in x3d_ids
        and name.startswith(_STATIC_TRANSFER_PREFIXES)
    ]
    static_ids = {id(parameter) for parameter in static_parameters}
    dynamic_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
        and id(parameter) not in x3d_ids
        and id(parameter) not in static_ids
    ]
    expected = [parameter for parameter in model.parameters() if parameter.requires_grad]
    partitioned = dynamic_parameters + static_parameters + x3d_parameters
    if len(partitioned) != len(expected) or len({id(p) for p in partitioned}) != len(expected):
        raise RuntimeError("Full optimizer groups must partition trainable parameters")
    return dynamic_parameters, static_parameters, x3d_parameters


def _migrate_legacy_x3d_optimizer_state(
    state: dict[str, Any], projection_parameter_count: int
) -> dict[str, Any]:
    """Move the X3D adapter from the legacy backbone group into the main group."""

    if projection_parameter_count == 0:
        return state
    groups = [dict(group) for group in state["param_groups"]]
    if len(groups) != 2 or projection_parameter_count > len(groups[1]["params"]):
        raise ValueError("legacy X3D optimizer groups cannot be migrated")
    groups[0]["params"] = list(groups[0]["params"])
    groups[1]["params"] = list(groups[1]["params"])
    if projection_parameter_count:
        groups[0]["params"].extend(groups[1]["params"][-projection_parameter_count:])
        groups[1]["params"] = groups[1]["params"][:-projection_parameter_count]
    return {**state, "param_groups": groups}


def _loss_options(
    experiment_variant: str,
    grounding_weight: float,
    trajectory_weight: float = 0.0,
    trajectory_beta: float = 0.05,
    trajectory_scale: float = 0.0758,
    transition_weight: float = 0.1,
    transition_motion_threshold: float = 0.15,
    future_branch_weight: float = 0.1,
) -> dict[str, float]:
    if trajectory_weight and experiment_variant != "full":
        raise ValueError(f"{experiment_variant} does not support trajectory supervision")
    if experiment_variant in {"rgb-only", "skeleton-only"}:
        if grounding_weight:
            raise ValueError(
                f"{experiment_variant} does not support grounding or trajectory supervision"
            )
        return {
            "semantic_multiscale_weight": 0.0,
            "skeleton_weight": 0.0,
            "future_branch_weight": 0.0,
            "grounding_weight": 0.0,
            "smoothness_weight": 0.0,
            "trajectory_weight": 0.0,
            "transition_weight": 0.0,
        }
    return {
        "future_branch_weight": (future_branch_weight if experiment_variant == "full" else 0.5),
        "grounding_weight": grounding_weight,
        "trajectory_weight": trajectory_weight if experiment_variant == "full" else 0.0,
        "trajectory_beta": trajectory_beta,
        "trajectory_scale": trajectory_scale,
        "transition_weight": transition_weight if experiment_variant == "full" else 0.0,
        "transition_motion_threshold": transition_motion_threshold,
    }


def _dynamic_routing_alpha(epoch: int, warmup_epochs: int, ramp_epochs: int) -> float:
    if min(epoch, warmup_epochs, ramp_epochs) < 0:
        raise ValueError("routing schedule values must be non-negative")
    if epoch < warmup_epochs:
        return 0.0
    if ramp_epochs == 0:
        return 1.0
    return min(1.0, (epoch - warmup_epochs + 1) / ramp_epochs)


def _evaluation_dynamic_routing_alpha(
    checkpoint: Mapping[str, Any],
    experiment_variant: str,
    override: float | None,
) -> float:
    """Recover the routing state that produced a saved checkpoint."""

    if override is not None:
        return override
    if experiment_variant == "static-routing":
        return 0.0
    progress = checkpoint.get("progress")
    epoch = (
        int(progress["partial_epoch"])
        if isinstance(progress, Mapping) and "partial_epoch" in progress
        else int(checkpoint["epoch"])
    )
    checkpoint_arguments = checkpoint.get("arguments", {})
    return _dynamic_routing_alpha(
        epoch,
        int(checkpoint_arguments.get("static_routing_warmup_epochs", 0)),
        int(checkpoint_arguments.get("dynamic_routing_ramp_epochs", 0)),
    )


def _train_worker(args: argparse.Namespace) -> None:
    if (
        min(args.epochs, args.annotations_per_gpu) < 1
        or args.workers < 0
        or args.freeze_x3d_epochs < 0
        or args.checkpoint_every_batches < 0
        or args.static_routing_warmup_epochs < 0
        or args.dynamic_routing_ramp_epochs < 0
    ):
        raise ValueError(
            "epochs and annotations-per-gpu must be positive; workers and "
            "freeze-x3d-epochs and checkpoint-every-batches must be non-negative"
        )
    if (
        min(
            args.lr,
            args.static_transfer_lr,
            args.x3d_lr,
            args.source_pose_fps,
            args.trajectory_beta,
            args.trajectory_scale,
            args.transition_motion_threshold,
        )
        <= 0
        or min(
            args.weight_decay,
            args.grad_clip,
            args.future_branch_weight,
            args.trajectory_weight,
            args.transition_weight,
        )
        < 0
    ):
        raise ValueError("optimizer options are invalid")
    if args.experiment_variant != "full" and (
        args.static_routing_warmup_epochs or args.dynamic_routing_ramp_epochs
    ):
        raise ValueError("dynamic routing schedule is only supported by the full variant")
    if args.grounding_weight > 0 and args.train_interaction_targets is None:
        raise ValueError("positive grounding weight requires train interaction targets")
    if (
        args.experiment_variant == "full"
        and (args.trajectory_weight > 0 or args.transition_weight > 0)
        and (args.train_future_pose_dir is None or args.val_future_pose_dir is None)
    ):
        raise ValueError("future supervision requires train and validation future pose")
    if args.transfer_static_to_full and args.resume is None:
        raise ValueError("--transfer-static-to-full requires --resume")
    if args.transfer_static_to_full and args.evaluate_only:
        raise ValueError("static-to-full transfer starts a new run and cannot evaluate-only")
    if args.evaluate_only and args.resume is None:
        raise ValueError("--evaluate-only requires --resume")
    if args.evaluation_routing_alpha is not None and (
        not args.evaluate_only or not 0 <= args.evaluation_routing_alpha <= 1
    ):
        raise ValueError("evaluation routing alpha requires evaluate-only and must be in [0,1]")
    needs_dinov2, needs_x3d = backbone_requirements(args.experiment_variant)
    if needs_dinov2 and not args.dinov2_revision:
        raise ValueError("DINOv2 variants require --dinov2-revision or DINOV2_REVISION")
    pose_coverage = (
        args.min_observation_frame_coverage,
        args.min_observation_joint_coverage,
        args.min_root_coverage,
        args.min_median_confidence,
        args.min_active_hand_coverage,
    )
    if any(not 0 <= value <= 1 for value in pose_coverage):
        raise ValueError("observation pose coverage thresholds must be in [0, 1]")
    if not 0 <= args.min_future_pose_frame_coverage <= 1:
        raise ValueError("future pose frame coverage threshold must be in [0, 1]")

    horizons = tuple(sorted(float(value) for value in args.horizons))
    if horizons != REQUIRED_HORIZONS:
        raise ValueError(f"training requires exactly the four horizons {REQUIRED_HORIZONS}")
    if args.max_missing_frame_gap < 0:
        raise ValueError("max_missing_frame_gap must be non-negative")
    distributed = initialize_distributed(args.device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = distributed.device
    autocast_dtype = _resolve_autocast_dtype(args.precision, device)
    mapping = load_label_mapping(args.label_mapping)
    config = SkeletonFutureConfig(
        num_classes=len(mapping),
        experiment_variant=args.experiment_variant,
    )
    mapping_sha256 = file_sha256(args.label_mapping)
    mapping_metadata_path = args.label_mapping.with_suffix(
        args.label_mapping.suffix + ".metadata.json"
    )
    if not mapping_metadata_path.is_file():
        raise ValueError("training requires final mapping metadata from prepare.py final-mapping")
    mapping_metadata = json.loads(mapping_metadata_path.read_text(encoding="utf-8"))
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
        raise ValueError("training label mapping is not the train-only final usable vocabulary")
    mapping_contract = CorePreflightContract.from_mapping(
        mapping_metadata.get("preflight_contract", {})
    )
    if any(
        mapping_metadata.get(name) != value for name, value in mapping_contract.to_dict().items()
    ):
        raise ValueError("final mapping contains inconsistent preflight contract metadata")
    mapping_spatial_contract = SpatialFrameContract.from_mapping(
        mapping_metadata.get("spatial_frame_contract", {})
    )
    if mapping_spatial_contract != DEFAULT_SPATIAL_FRAME_CONTRACT:
        raise ValueError("training spatial frame contract differs from the final mapping")
    current_contract = CorePreflightContract(
        required_horizons=horizons,
        observation_frames=config.observation_frames,
        model_fps=float(config.fps),
        source_pose_fps=float(args.source_pose_fps),
        min_observation_frame_coverage=float(args.min_observation_frame_coverage),
        min_observation_joint_coverage=float(args.min_observation_joint_coverage),
        min_root_coverage=float(args.min_root_coverage),
        min_median_confidence=float(args.min_median_confidence),
        min_active_hand_coverage=float(args.min_active_hand_coverage),
        max_missing_frame_gap=args.max_missing_frame_gap,
        min_usable_annotation_count=mapping_contract.min_usable_annotation_count,
    )
    if current_contract != mapping_contract:
        raise ValueError("training preflight settings differ from the final mapping contract")
    prototypes = load_action_text_prototypes(
        args.prototypes,
        num_classes=config.num_classes,
        semantic_dim=config.semantic_dim,
    )
    prototype_metadata = load_prototype_metadata(args.prototypes)
    if prototype_metadata.get("mapping_sha256") != mapping_sha256:
        raise ValueError("prototype artifact was generated from a different label mapping")
    _validate_prototype_collisions(
        prototypes,
        mapping,
        load_label_descriptions(args.label_mapping),
    )
    streams = load_take_streams(args.takes)
    train_samples = _build_samples_from_manifest(
        args.train_usable_manifest,
        args.train_annotations,
        args.label_mapping,
        mapping,
        args.takes,
        streams,
        split="train",
        contract=current_contract,
        data_root=args.data_root,
        tracked_pose_dir=args.train_tracked_pose_dir,
        limit=args.limit_train_samples,
        expected_calibration_manifest_sha256=mapping_metadata["calibration_manifest_sha256"],
    )
    val_samples = _build_samples_from_manifest(
        args.val_usable_manifest,
        args.val_annotations,
        args.label_mapping,
        mapping,
        args.takes,
        streams,
        split="val",
        contract=current_contract,
        data_root=args.data_root,
        tracked_pose_dir=args.val_tracked_pose_dir,
        limit=args.limit_val_samples,
    )
    if not train_samples or not val_samples:
        raise ValueError("no complete train/validation samples match the downloaded takes")
    future_pose_coverage: dict[str, dict[str, Any]] = {}
    if args.experiment_variant == "full" and (
        args.trajectory_weight > 0 or args.transition_weight > 0
    ):
        for split, samples, directory in (
            ("train", train_samples, args.train_future_pose_dir),
            ("val", val_samples, args.val_future_pose_dir),
        ):
            if directory is None:
                raise RuntimeError("future pose directory validation was bypassed")
            identity_summary = _validate_future_pose_identity_artifacts(samples, directory)
            coverage_summary = summarize_future_pose_coverage(
                samples,
                future_pose_dir=directory,
                source_pose_fps=args.source_pose_fps,
                transition_steps=config.future_transition_steps,
            )
            coverage_summary["identity_provenance"] = identity_summary
            future_pose_coverage[split] = coverage_summary
            failed = [
                name
                for name in ("frame_coverage", "routing_joint_coverage")
                if coverage_summary[name] < args.min_future_pose_frame_coverage
            ]
            if failed:
                raise ValueError(
                    f"{split} future pose {', '.join(failed)} is below "
                    f"{args.min_future_pose_frame_coverage:.4f}: {coverage_summary}"
                )
    train_val_take_overlap = _validate_split_take_disjoint(train_samples, val_samples)
    train_label_ids = [sample.label_id for sample in train_samples]
    val_label_ids = [sample.label_id for sample in val_samples]
    train_class_counts = _class_counts(train_label_ids, config.num_classes)
    val_class_counts = _class_counts(val_label_ids, config.num_classes)
    smoke_run = any(
        value is not None
        for value in (args.limit_train_samples, args.limit_val_samples, args.max_batches)
    )
    missing_train_step_ids = _validate_train_class_coverage(
        mapping,
        train_class_counts,
        min_count=current_contract.min_usable_annotation_count,
        smoke_run=smoke_run,
    )
    missing_val_step_ids = _validate_val_class_coverage(
        mapping, val_class_counts, smoke_run=smoke_run
    )

    train_targets, train_target_metadata = _load_targets(args.train_interaction_targets)
    val_targets, val_target_metadata = _load_targets(args.val_interaction_targets)
    train_calibration_hash = calibration_manifest_sha256(train_samples)
    val_calibration_hash = calibration_manifest_sha256(val_samples)
    _validate_target_metadata(
        train_target_metadata,
        mapping_sha256=mapping_sha256,
        annotations_sha256=file_sha256(args.train_annotations),
        takes_sha256=file_sha256(args.takes),
        usable_manifest_sha256=file_sha256(args.train_usable_manifest),
        calibration_manifest_sha256=train_calibration_hash,
        contract=current_contract,
        config=config,
        horizons=horizons,
        split="train",
        display_name="train",
    )
    _validate_target_metadata(
        val_target_metadata,
        mapping_sha256=mapping_sha256,
        annotations_sha256=file_sha256(args.val_annotations),
        takes_sha256=file_sha256(args.takes),
        usable_manifest_sha256=file_sha256(args.val_usable_manifest),
        calibration_manifest_sha256=val_calibration_hash,
        contract=current_contract,
        config=config,
        horizons=horizons,
        split="val",
        display_name="validation",
    )
    if args.grounding_weight > 0 and not any(
        bool(target["valid"].any()) for target in (train_targets or {}).values()
    ):
        raise ValueError("positive grounding weight requires at least one valid object target")
    train_dataset = EgoExo4DAnticipationDataset(
        train_samples,
        label_mapping=mapping,
        class_text_embeddings=prototypes,
        num_classes=config.num_classes,
        interaction_targets=train_targets,
        future_pose_dir=args.train_future_pose_dir,
        future_transition_steps=config.future_transition_steps,
        observation_frames=config.observation_frames,
        model_fps=config.fps,
        source_pose_fps=args.source_pose_fps,
        min_pose_confidence=config.min_pose_confidence,
        scout_frames=config.scout_frames,
    )
    val_dataset = EgoExo4DAnticipationDataset(
        val_samples,
        label_mapping=mapping,
        class_text_embeddings=prototypes,
        num_classes=config.num_classes,
        interaction_targets=val_targets,
        future_pose_dir=args.val_future_pose_dir,
        future_transition_steps=config.future_transition_steps,
        observation_frames=config.observation_frames,
        model_fps=config.fps,
        source_pose_fps=args.source_pose_fps,
        min_pose_confidence=config.min_pose_confidence,
        scout_frames=config.scout_frames,
    )
    loader_options = {
        "batch_size": args.annotations_per_gpu,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    if args.workers > 0:
        loader_options.update(
            persistent_workers=True,
            prefetch_factor=1,
            multiprocessing_context="spawn",
        )
    global_batch_size = distributed.world_size * args.annotations_per_gpu
    if args.train_sampling == "sqrt-balanced":
        steps_per_epoch = math.ceil(len(train_dataset) / global_batch_size)
        samples_per_rank = steps_per_epoch * args.annotations_per_gpu
        train_sampler: EpochWeightedAnnotationSampler | NaturalDistributedAnnotationSampler = (
            EpochWeightedAnnotationSampler(
                _sqrt_inverse_frequency_weights(train_label_ids, config.num_classes),
                samples_per_rank,
                args.seed,
                distributed.rank,
                distributed.world_size,
            )
        )
    else:
        train_sampler = NaturalDistributedAnnotationSampler(
            len(train_dataset),
            args.annotations_per_gpu,
            args.seed,
            distributed.rank,
            distributed.world_size,
        )
        samples_per_rank = len(train_sampler)
        steps_per_epoch = math.ceil(samples_per_rank / args.annotations_per_gpu)
    if steps_per_epoch < 1:
        raise ValueError("training set is smaller than one complete global annotation batch")
    optimizer_updates_per_epoch = (
        steps_per_epoch if args.max_batches is None else min(steps_per_epoch, args.max_batches)
    )
    train_loader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        **loader_options,
    )
    val_loader = DataLoader(
        val_dataset,
        sampler=StridedDistributedSampler(
            len(val_dataset), distributed.rank, distributed.world_size
        ),
        **loader_options,
    )

    pinned_dinov2_repo = (
        _resolve_pinned_dinov2_repo(
            args.dinov2_repo,
            args.dinov2_source,
            args.dinov2_revision,
        )
        if needs_dinov2
        else None
    )

    def load_pretrained_backbones():
        scene_encoder = (
            DINOv2Encoder(
                torch.hub.load(
                    pinned_dinov2_repo,
                    args.dinov2_model,
                    source=args.dinov2_source,
                    trust_repo=True,
                )
            )
            if needs_dinov2
            else torch.nn.Identity()
        )
        local_video_encoder = (
            X3DFeatureEncoder.load_pretrained_x3d_s(
                output_dim=config.video_dim, input_fps=config.fps
            )
            if needs_x3d
            else torch.nn.Identity()
        )
        checkpoint_hash = _verify_x3d_s_checkpoint() if needs_x3d else None
        return scene_encoder, local_video_encoder, checkpoint_hash

    if distributed.is_rank0:
        scene_encoder, local_video_encoder, x3d_checkpoint_sha256 = load_pretrained_backbones()
        if dist.is_initialized():
            dist.barrier()
    else:
        dist.barrier()
        scene_encoder, local_video_encoder, x3d_checkpoint_sha256 = load_pretrained_backbones()
    model = SkeletonFutureAnticipator(
        config,
        scene_encoder=scene_encoder,
        local_video_encoder=local_video_encoder,
        class_text_embeddings=prototypes,
    ).to(device)
    train_loss_options = _loss_options(
        args.experiment_variant,
        args.grounding_weight,
        args.trajectory_weight,
        args.trajectory_beta,
        args.trajectory_scale,
        args.transition_weight,
        args.transition_motion_threshold,
        args.future_branch_weight,
    )
    val_loss_options = _loss_options(
        args.experiment_variant,
        args.grounding_weight if val_targets is not None else 0.0,
        args.trajectory_weight,
        args.trajectory_beta,
        args.trajectory_scale,
        args.transition_weight,
        args.transition_motion_threshold,
        args.future_branch_weight,
    )
    train_criterion = SkeletonFutureLoss(**train_loss_options).to(device)
    val_criterion = SkeletonFutureLoss(
        **val_loss_options,
        distributed_backward=False,
    ).to(device)

    if args.experiment_variant == "full":
        dynamic_parameters, static_parameters, x3d_parameters = _full_optimizer_parameters(model)
        parameter_groups = [
            {"params": dynamic_parameters, "lr": args.lr, "name": "dynamic"},
            {
                "params": static_parameters,
                "lr": args.static_transfer_lr,
                "name": "static_transfer",
            },
        ]
    else:
        main_parameters, x3d_parameters = _x3d_optimizer_parameters(model)
        parameter_groups = [{"params": main_parameters, "lr": args.lr, "name": "main"}]
    if x3d_parameters:
        parameter_groups.append({"params": x3d_parameters, "lr": args.x3d_lr, "name": "x3d"})
    optimizer = torch.optim.AdamW(parameter_groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    argument_record = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    argument_record.update(
        {
            "label_mapping_sha256": mapping_sha256,
            "prototype_sha256": file_sha256(args.prototypes),
            "prototype_metadata": prototype_metadata,
            "x3d_checkpoint_sha256": x3d_checkpoint_sha256,
            "train_interaction_targets_sha256": (
                file_sha256(args.train_interaction_targets)
                if args.train_interaction_targets is not None
                else None
            ),
            "val_interaction_targets_sha256": (
                file_sha256(args.val_interaction_targets)
                if args.val_interaction_targets is not None
                else None
            ),
            "train_interaction_target_metadata": train_target_metadata,
            "val_interaction_target_metadata": val_target_metadata,
            "train_future_pose_sha256": _artifact_directory_sha256(args.train_future_pose_dir),
            "val_future_pose_sha256": _artifact_directory_sha256(args.val_future_pose_dir),
            "future_pose_frame_coverage": future_pose_coverage,
            "static_transfer_source": (str(args.resume) if args.transfer_static_to_full else None),
            "static_transfer_source_sha256": (
                file_sha256(args.resume)
                if args.transfer_static_to_full and args.resume is not None
                else None
            ),
            "world_size": distributed.world_size,
            "annotations_per_gpu": args.annotations_per_gpu,
            "sampling_unit": "annotation",
            "base_seed": args.seed,
            "required_horizons": list(REQUIRED_HORIZONS),
            "final_mapping_sha256": mapping_sha256,
            "train_usable_manifest_sha256": file_sha256(args.train_usable_manifest),
            "val_usable_manifest_sha256": file_sha256(args.val_usable_manifest),
            "train_calibration_manifest_sha256": train_calibration_hash,
            "val_calibration_manifest_sha256": val_calibration_hash,
            "preflight_contract": current_contract.to_dict(),
            "spatial_frame_contract": DEFAULT_SPATIAL_FRAME_CONTRACT.to_dict(),
            "optimizer_updates_per_epoch": optimizer_updates_per_epoch,
            "x3d_projection_optimizer_group": (
                "static_transfer" if args.experiment_variant == "full" else "main"
            ),
            "train_val_take_overlap": train_val_take_overlap,
            "missing_val_step_unique_ids": missing_val_step_ids,
        }
    )
    start_epoch = 0
    best_top1 = -1.0
    transferred_static_tensors: tuple[str, ...] = ()
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise TypeError("checkpoint must contain a dictionary")
        if args.transfer_static_to_full:
            _validate_static_to_full_transfer(checkpoint, argument_record)
            checkpoint_state = checkpoint.get("model")
            if not isinstance(checkpoint_state, Mapping):
                raise TypeError("checkpoint model state must be a mapping")
            transferred_static_tensors = _load_static_to_full_weights(model, checkpoint_state)
        else:
            _validate_resume_arguments(checkpoint, argument_record)
            model.load_state_dict(checkpoint["model"])
            optimizer_state = checkpoint["optimizer"]
            if checkpoint["arguments"].get("x3d_projection_optimizer_group") not in {
                "main",
                "static_transfer",
            }:
                projection = getattr(model.local_video_encoder, "output_projection", None)
                projection_parameter_count = (
                    len(tuple(projection.parameters())) if projection is not None else 0
                )
                optimizer_state = _migrate_legacy_x3d_optimizer_state(
                    optimizer_state, projection_parameter_count
                )
            optimizer.load_state_dict(optimizer_state)
            scheduler.load_state_dict(checkpoint["scheduler"])
            if not isinstance(checkpoint.get("torch_rng_state"), torch.Tensor) or not isinstance(
                checkpoint.get("python_random_state"), tuple
            ):
                raise ValueError("checkpoint is missing reproducible random-number states")
            torch.set_rng_state(checkpoint["torch_rng_state"])
            random.setstate(checkpoint["python_random_state"])
            if torch.cuda.is_available() and checkpoint.get("cuda_rng_states"):
                torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
            if torch.backends.mps.is_available() and isinstance(
                checkpoint.get("mps_rng_state"), torch.Tensor
            ):
                torch.mps.set_rng_state(checkpoint["mps_rng_state"])
            start_epoch = int(checkpoint["epoch"]) + 1
            best_top1 = float(checkpoint["best_top1"])
    model = _set_x3d_trainable(
        model,
        args.experiment_variant != "skeleton-only" and start_epoch >= args.freeze_x3d_epochs,
        distributed,
    )
    model = _wrap_distributed_model(model, distributed)
    if distributed.is_rank0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "config.json").write_text(
            json.dumps(argument_record, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    if dist.is_initialized():
        dist.barrier()

    if distributed.is_rank0:
        print(
            json.dumps(
                {
                    "device": str(device),
                    "precision": args.precision,
                    "experiment_variant": args.experiment_variant,
                    "world_size": distributed.world_size,
                    "annotations_per_gpu": args.annotations_per_gpu,
                    "horizons_per_annotation": 4,
                    "effective_windows_per_rank_step": 4 * args.annotations_per_gpu,
                    "global_annotations_per_step": distributed.world_size
                    * args.annotations_per_gpu,
                    "global_windows_per_step": distributed.world_size
                    * args.annotations_per_gpu
                    * 4,
                    "steps_per_epoch": steps_per_epoch,
                    "optimizer_updates_per_epoch": optimizer_updates_per_epoch,
                    "batches_per_rank": len(train_loader),
                    "global_annotation_draws_per_epoch": samples_per_rank * distributed.world_size,
                    "train_samples": len(train_dataset),
                    "val_samples": len(val_dataset),
                    "mapped_classes": config.num_classes,
                    "train_classes_present": int((train_class_counts > 0).sum()),
                    "val_classes_present": int((val_class_counts > 0).sum()),
                    "missing_train_step_unique_ids": missing_train_step_ids,
                    "missing_val_step_unique_ids": missing_val_step_ids,
                    "train_val_take_overlap": train_val_take_overlap,
                    "train_sampling": args.train_sampling,
                    "static_transfer_source": (
                        str(args.resume) if args.transfer_static_to_full else None
                    ),
                    "static_transfer_tensors": len(transferred_static_tensors),
                    "optimizer_reset_on_transfer": bool(args.transfer_static_to_full),
                    "future_pose_frame_coverage": future_pose_coverage,
                    "train_usable_manifest": str(args.train_usable_manifest),
                    "val_usable_manifest": str(args.val_usable_manifest),
                    "grounding": train_targets is not None and args.grounding_weight > 0,
                    "train_grounding_samples": sum(
                        any(
                            interaction_target_key(horizon) in (train_targets or {})
                            for horizon in sample.horizons
                        )
                        for sample in train_samples
                    ),
                    "train_grounding_valid_frames": sum(
                        int(target["valid"].sum()) for target in (train_targets or {}).values()
                    ),
                },
                ensure_ascii=False,
            )
        )
    if args.evaluate_only:
        eval_model = model.module if isinstance(model, DDP) else model
        evaluation_routing_alpha = _evaluation_dynamic_routing_alpha(
            checkpoint,
            args.experiment_variant,
            args.evaluation_routing_alpha,
        )
        eval_model.set_dynamic_routing_alpha(evaluation_routing_alpha)
        evaluation = {
            "checkpoint": str(args.resume),
            "checkpoint_sha256": file_sha256(args.resume),
            "checkpoint_epoch": start_epoch - 1,
            "split": "val",
            "dynamic_routing_alpha": eval_model.dynamic_routing_alpha,
            "samples": len(val_dataset),
            "metrics": run_epoch(
                eval_model,
                val_criterion,
                val_loader,
                device,
                max_batches=args.max_batches,
                autocast_dtype=autocast_dtype,
            ),
        }
        if distributed.is_rank0:
            temporary = args.output_dir / "evaluation.json.tmp"
            temporary.write_text(
                json.dumps(evaluation, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            temporary.replace(args.output_dir / "evaluation.json")
            print(json.dumps(evaluation, ensure_ascii=False))
        if distributed.initialized_here:
            dist.destroy_process_group()
        return
    for epoch in range(start_epoch, args.epochs):
        model = _set_x3d_trainable(
            model,
            args.experiment_variant != "skeleton-only" and epoch >= args.freeze_x3d_epochs,
            distributed,
        )
        routing_alpha = _dynamic_routing_alpha(
            epoch,
            args.static_routing_warmup_epochs,
            args.dynamic_routing_ramp_epochs,
        )
        checkpoint_model = model.module if isinstance(model, DDP) else model
        checkpoint_model.set_dynamic_routing_alpha(routing_alpha)
        if distributed.is_rank0:
            print(
                json.dumps(
                    {
                        "event": "routing_schedule",
                        "epoch": epoch + 1,
                        "dynamic_routing_alpha": routing_alpha,
                    }
                ),
                flush=True,
            )
        train_sampler.set_epoch(epoch)
        epoch_seed = deterministic_seed(args.seed, epoch, distributed.rank, "model_rng")
        random.seed(epoch_seed)
        torch.manual_seed(epoch_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(epoch_seed)
        step_checkpoint = functools.partial(
            _persist_step_checkpoint,
            args.output_dir,
            is_rank0=distributed.is_rank0,
            epoch=epoch,
            every_batches=args.checkpoint_every_batches,
            model=checkpoint_model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_top1=best_top1,
            arguments=argument_record,
        )
        train_batches = optimizer_updates_per_epoch
        val_batches = min(
            len(val_loader),
            args.max_batches if args.max_batches is not None else len(val_loader),
        )
        later_epoch_batches = (args.epochs - epoch - 1) * (train_batches + val_batches)
        train_progress = _make_progress_callback(
            phase="train",
            epoch=epoch,
            epochs=args.epochs,
            total_batches=train_batches,
            remaining_after_phase_batches=val_batches + later_epoch_batches,
            is_rank0=distributed.is_rank0,
        )

        def train_batch_end(
            batch_in_epoch: int,
            running_metrics: dict[str, float],
            checkpoint: Callable[[int], None] = step_checkpoint,
            progress: Callable[[int, dict[str, float]], None] | None = train_progress,
        ) -> None:
            checkpoint(batch_in_epoch)
            if progress is not None:
                progress(batch_in_epoch, running_metrics)

        train_metrics = run_epoch(
            model,
            train_criterion,
            train_loader,
            device,
            optimizer=optimizer,
            grad_clip=args.grad_clip,
            max_batches=args.max_batches,
            autocast_dtype=autocast_dtype,
            batch_end_callback=train_batch_end,
        )
        sampled_labels = torch.tensor(
            [train_label_ids[index] for index in train_sampler.last_indices],
            device=device,
            dtype=torch.long,
        )
        sampled_histogram = torch.bincount(sampled_labels, minlength=config.num_classes)
        if dist.is_initialized():
            dist.all_reduce(sampled_histogram)
        train_metrics["sampled_unique_annotation_ratio_rank"] = len(
            set(train_sampler.last_indices)
        ) / len(train_sampler.last_indices)
        train_metrics["global_class_histogram"] = sampled_histogram.tolist()
        eval_model = model.module if isinstance(model, DDP) else model
        val_progress = _make_progress_callback(
            phase="val",
            epoch=epoch,
            epochs=args.epochs,
            total_batches=val_batches,
            remaining_after_phase_batches=later_epoch_batches,
            is_rank0=distributed.is_rank0,
        )
        val_metrics = run_epoch(
            eval_model,
            val_criterion,
            val_loader,
            device,
            max_batches=args.max_batches,
            autocast_dtype=autocast_dtype,
            batch_end_callback=val_progress,
        )
        scheduler.step()
        is_best = val_metrics["top1"] > best_top1
        best_top1 = max(best_top1, val_metrics["top1"])
        epoch_result = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        _persist_epoch_outputs(
            args.output_dir,
            is_rank0=distributed.is_rank0,
            epoch=epoch,
            model=checkpoint_model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_top1=best_top1,
            arguments=argument_record,
            is_best=is_best,
            result=epoch_result,
        )
    if distributed.initialized_here:
        dist.destroy_process_group()


@dataclass(frozen=True)
class ExecutionMode:
    kind: str
    world_size: int


def resolve_execution_mode(
    args: argparse.Namespace,
    *,
    cuda_count: int | None = None,
    environment: dict[str, str] | None = None,
) -> ExecutionMode:
    """Resolve single, external torchrun, or local CUDA spawn execution."""

    env = os.environ if environment is None else environment
    explicit_cuda_index = args.device.startswith("cuda:")
    if args.ddp == "on" and explicit_cuda_index:
        raise ValueError("--ddp on cannot be combined with an explicit CUDA device index")
    external_world_size = int(env.get("WORLD_SIZE", "1"))
    if external_world_size > 1:
        if args.ddp == "off":
            raise ValueError("--ddp off cannot be used inside an external distributed launch")
        return ExecutionMode("external", external_world_size)
    count = torch.cuda.device_count() if cuda_count is None else cuda_count
    cuda_eligible = args.device in {"auto", "cuda"}
    if args.ddp == "off":
        return ExecutionMode("single", 1)
    if args.ddp == "on":
        if not cuda_eligible or count < 2:
            raise ValueError("--ddp on requires at least two visible CUDA devices")
        return ExecutionMode("local", count)
    if explicit_cuda_index:
        return ExecutionMode("single", 1)
    if cuda_eligible and count >= 2:
        return ExecutionMode("local", count)
    return ExecutionMode("single", 1)


def _local_spawn_worker(
    local_rank: int,
    world_size: int,
    args: argparse.Namespace,
    master_port: int,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(local_rank)
    os.environ["LOCAL_RANK"] = str(local_rank)
    _train_worker(args)


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    mode = resolve_execution_mode(args)
    args.execution_mode = mode.kind
    if mode.kind == "local":
        mp.spawn(
            _local_spawn_worker,
            args=(mode.world_size, args, _free_local_port()),
            nprocs=mode.world_size,
            join=True,
        )
    else:
        _train_worker(args)


if __name__ == "__main__":
    main()
