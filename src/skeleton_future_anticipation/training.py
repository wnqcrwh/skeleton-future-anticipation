from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .config import SkeletonFutureConfig
from .ego_exo4d import (
    EgoExo4DAnticipationDataset,
    build_anticipation_windows,
    build_observation_timestamps,
    build_sample_manifest,
    file_sha256,
    interaction_target_key,
    load_action_text_prototypes,
    load_egopose_2d,
    load_interaction_target_artifact,
    load_keystep_segments,
    load_label_mapping,
    load_prototype_metadata,
    load_take_streams,
)
from .losses import SkeletonFutureLoss
from .model import DINOv2Encoder, SkeletonFutureAnticipator, X3DFeatureEncoder


def select_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=device.type == "cuda")
        if isinstance(value, torch.Tensor)
        else value
        for key, value in batch.items()
    }


def _forward_loss(
    model: SkeletonFutureAnticipator,
    criterion: SkeletonFutureLoss,
    batch: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    outputs = model(
        batch["exo_video"],
        batch["tracked_pose"],
        batch["horizon"],
        batch["future_ego_video"],
        batch["future_ego_valid"],
    )
    losses = criterion(
        outputs,
        batch["target"],
        future_pose3d=batch["future_pose3d"],
        future_pose3d_valid=batch["future_pose3d_valid"],
        future_pose3d_boundary_index=batch["future_pose3d_boundary_index"],
        future_pose3d_search_start_index=batch["future_pose3d_search_start_index"],
        future_pose2d=batch["future_pose2d"],
        future_pose2d_valid=batch["future_pose2d_valid"],
        future_pose2d_search_start_index=batch["future_pose2d_search_start_index"],
        interaction_object_mask=batch.get("interaction_object_mask"),
        interaction_object_valid=batch.get("interaction_object_valid"),
        interaction_object_confidence=batch.get("interaction_object_confidence"),
    )
    return outputs, losses


def run_epoch(
    model: SkeletonFutureAnticipator,
    criterion: SkeletonFutureLoss,
    loader: DataLoader,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float = 1.0,
    max_batches: int | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    criterion.train(training)
    loss_sums: defaultdict[str, float] = defaultdict(float)
    examples = top1 = top5 = 0
    class_total = torch.zeros(model.config.num_classes, dtype=torch.long)
    class_correct = torch.zeros_like(class_total)
    started = time.perf_counter()

    for batch_index, raw_batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        batch = move_batch_to_device(raw_batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            outputs, losses = _forward_loss(model, criterion, batch)
            if training:
                losses["loss"].backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

        targets = batch["target"]
        batch_size = targets.shape[0]
        predictions = outputs["logits"].argmax(dim=-1)
        top_ids = outputs["logits"].topk(min(5, outputs["logits"].shape[-1]), dim=-1).indices
        correct = predictions == targets
        examples += batch_size
        top1 += int(correct.sum())
        top5 += int((top_ids == targets[:, None]).any(dim=-1).sum())
        class_total += torch.bincount(targets.detach().cpu(), minlength=model.config.num_classes)
        class_correct += torch.bincount(
            targets[correct].detach().cpu(), minlength=model.config.num_classes
        )
        for name, value in losses.items():
            if value.ndim == 0:
                loss_sums[name] += float(value.detach()) * batch_size

    if examples == 0:
        raise ValueError("the DataLoader produced no batches")
    present = class_total > 0
    metrics = {name: value / examples for name, value in loss_sums.items()}
    metrics.update(
        {
            "top1": top1 / examples,
            "top5": top5 / examples,
            "mean_recall": float((class_correct[present] / class_total[present]).float().mean()),
            "examples": float(examples),
            "seconds": time.perf_counter() - started,
        }
    )
    return metrics


def _build_samples(
    annotations: Path,
    mapping: dict[int, int],
    streams: dict,
    *,
    data_root: Path,
    body_pose_dir: Path,
    camera_pose_dir: Path,
    horizons: tuple[float, ...],
    observation_frames: int,
    model_fps: float,
    source_pose_fps: float,
    min_observation_frame_coverage: float,
    min_observation_joint_coverage: float,
    limit: int | None,
) -> tuple[list, dict[str, int]]:
    segments = load_keystep_segments(annotations, label_mapping=mapping, skip_invalid=True)
    windows = build_anticipation_windows(segments, observation_seconds=4.0, horizons=horizons)
    samples = build_sample_manifest(
        windows,
        streams,
        data_root=data_root,
        body_pose_dir=body_pose_dir,
        camera_pose_dir=camera_pose_dir,
        require_pose=False,
    )
    usable = []
    rejected: Counter[str] = Counter()
    for sample in samples:
        if not sample.exo_video.is_file() or not sample.ego_video.is_file():
            rejected["missing_video"] += 1
            continue
        try:
            observation_times = build_observation_timestamps(
                sample.window, num_frames=observation_frames, fps=model_fps
            )
            pose = load_egopose_2d(
                sample.body_pose,
                sample.camera_pose,
                observation_times,
                camera=sample.exo_camera,
                source_fps=source_pose_fps,
            )
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            rejected["invalid_pose_or_camera"] += 1
            continue
        frame_coverage = float(pose.valid.any(dim=-1).float().mean())
        joint_coverage = float(pose.valid.float().mean())
        if frame_coverage < min_observation_frame_coverage:
            rejected["insufficient_observation_frames"] += 1
            continue
        if joint_coverage < min_observation_joint_coverage:
            rejected["insufficient_observation_joints"] += 1
            continue
        usable.append(sample)
    if limit is not None:
        usable = usable[:limit]
    return usable, dict(rejected)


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
    config: SkeletonFutureConfig,
    horizons: tuple[float, ...],
    name: str,
) -> None:
    if metadata is None:
        return
    expected = {
        "mapping_sha256": mapping_sha256,
        "annotations_sha256": annotations_sha256,
        "takes_sha256": takes_sha256,
        "observation_frames": config.observation_frames,
        "model_fps": float(config.fps),
        "scout_frames": config.scout_frames,
        "patch_size": 14,
        "horizons": [float(value) for value in horizons],
    }
    mismatched = [key for key, value in expected.items() if metadata.get(key) != value]
    if mismatched:
        raise ValueError(f"{name} interaction-target metadata differs for: {', '.join(mismatched)}")


def _validate_resume_arguments(
    checkpoint: dict[str, Any], current: dict[str, Any]
) -> None:
    previous = checkpoint.get("arguments")
    if not isinstance(previous, dict):
        raise TypeError("checkpoint has no reproducible argument record")
    invariant_keys = (
        "label_mapping_sha256",
        "prototype_sha256",
        "train_interaction_targets_sha256",
        "val_interaction_targets_sha256",
        "horizons",
        "teacher_fps",
        "source_pose_fps",
        "min_observation_frame_coverage",
        "min_observation_joint_coverage",
        "epochs",
        "lr",
        "x3d_lr",
        "weight_decay",
        "grounding_weight",
        "dinov2_model",
        "dinov2_source",
    )
    mismatched = [key for key in invariant_keys if previous.get(key) != current.get(key)]
    if mismatched:
        raise ValueError(f"checkpoint training contract differs for: {', '.join(mismatched)}")


def _save_checkpoint(
    path: Path,
    *,
    epoch: int,
    model: SkeletonFutureAnticipator,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    best_top1: float,
    arguments: dict[str, Any],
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Ego-Exo4D anticipation model")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--takes", type=Path, required=True)
    parser.add_argument("--label-mapping", type=Path, required=True)
    parser.add_argument("--train-annotations", type=Path, required=True)
    parser.add_argument("--val-annotations", type=Path, required=True)
    parser.add_argument("--train-body-pose-dir", type=Path, required=True)
    parser.add_argument("--train-camera-pose-dir", type=Path, required=True)
    parser.add_argument("--val-body-pose-dir", type=Path, required=True)
    parser.add_argument("--val-camera-pose-dir", type=Path, required=True)
    parser.add_argument("--prototypes", type=Path, required=True)
    parser.add_argument("--train-interaction-targets", type=Path)
    parser.add_argument("--val-interaction-targets", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/default"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--x3d-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--grounding-weight", type=float, default=0.0)
    parser.add_argument("--teacher-fps", type=float, default=10.0)
    parser.add_argument("--source-pose-fps", type=float, default=30.0)
    parser.add_argument("--min-observation-frame-coverage", type=float, default=0.75)
    parser.add_argument("--min-observation-joint-coverage", type=float, default=0.5)
    parser.add_argument("--horizons", type=float, nargs="+", default=(0.5, 1.0, 2.0, 4.0))
    parser.add_argument("--limit-train-samples", type=int)
    parser.add_argument("--limit-val-samples", type=int)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dinov2-repo", default="facebookresearch/dinov2")
    parser.add_argument("--dinov2-model", default="dinov2_vits14")
    parser.add_argument("--dinov2-source", choices=("github", "local"), default="github")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0:
        raise ValueError("epochs and batch size must be positive; workers must be non-negative")
    if min(args.lr, args.x3d_lr, args.teacher_fps, args.source_pose_fps) <= 0 or min(
        args.weight_decay, args.grad_clip
    ) < 0:
        raise ValueError("optimizer options are invalid")
    if args.grounding_weight > 0 and args.train_interaction_targets is None:
        raise ValueError("positive grounding weight requires train interaction targets")
    pose_coverage = (
        args.min_observation_frame_coverage,
        args.min_observation_joint_coverage,
    )
    if any(not 0 <= value <= 1 for value in pose_coverage):
        raise ValueError("observation pose coverage thresholds must be in [0, 1]")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = select_device(args.device)
    config = SkeletonFutureConfig()
    mapping = load_label_mapping(args.label_mapping)
    mapping_sha256 = file_sha256(args.label_mapping)
    prototypes = load_action_text_prototypes(
        args.prototypes,
        num_classes=config.num_classes,
        semantic_dim=config.semantic_dim,
    )
    prototype_metadata = load_prototype_metadata(args.prototypes)
    if prototype_metadata.get("mapping_sha256") != mapping_sha256:
        raise ValueError("prototype artifact was generated from a different label mapping")
    streams = load_take_streams(args.takes)
    horizons = tuple(args.horizons)
    train_samples, train_rejected = _build_samples(
        args.train_annotations,
        mapping,
        streams,
        data_root=args.data_root,
        body_pose_dir=args.train_body_pose_dir,
        camera_pose_dir=args.train_camera_pose_dir,
        horizons=horizons,
        observation_frames=config.observation_frames,
        model_fps=config.fps,
        source_pose_fps=args.source_pose_fps,
        min_observation_frame_coverage=args.min_observation_frame_coverage,
        min_observation_joint_coverage=args.min_observation_joint_coverage,
        limit=args.limit_train_samples,
    )
    val_samples, val_rejected = _build_samples(
        args.val_annotations,
        mapping,
        streams,
        data_root=args.data_root,
        body_pose_dir=args.val_body_pose_dir,
        camera_pose_dir=args.val_camera_pose_dir,
        horizons=horizons,
        observation_frames=config.observation_frames,
        model_fps=config.fps,
        source_pose_fps=args.source_pose_fps,
        min_observation_frame_coverage=args.min_observation_frame_coverage,
        min_observation_joint_coverage=args.min_observation_joint_coverage,
        limit=args.limit_val_samples,
    )
    if not train_samples or not val_samples:
        raise ValueError("no complete train/validation samples match the downloaded takes")

    train_targets, train_target_metadata = _load_targets(args.train_interaction_targets)
    val_targets, val_target_metadata = _load_targets(args.val_interaction_targets)
    _validate_target_metadata(
        train_target_metadata,
        mapping_sha256=mapping_sha256,
        annotations_sha256=file_sha256(args.train_annotations),
        takes_sha256=file_sha256(args.takes),
        config=config,
        horizons=horizons,
        name="train",
    )
    _validate_target_metadata(
        val_target_metadata,
        mapping_sha256=mapping_sha256,
        annotations_sha256=file_sha256(args.val_annotations),
        takes_sha256=file_sha256(args.takes),
        config=config,
        horizons=horizons,
        name="validation",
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
        observation_frames=config.observation_frames,
        model_fps=config.fps,
        teacher_fps=args.teacher_fps,
        source_pose_fps=args.source_pose_fps,
        scout_frames=config.scout_frames,
    )
    val_dataset = EgoExo4DAnticipationDataset(
        val_samples,
        label_mapping=mapping,
        class_text_embeddings=prototypes,
        num_classes=config.num_classes,
        interaction_targets=val_targets,
        observation_frames=config.observation_frames,
        model_fps=config.fps,
        teacher_fps=args.teacher_fps,
        source_pose_fps=args.source_pose_fps,
        scout_frames=config.scout_frames,
    )
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

    dinov2 = torch.hub.load(
        args.dinov2_repo,
        args.dinov2_model,
        source=args.dinov2_source,
        trust_repo=True,
    )
    model = SkeletonFutureAnticipator(
        config,
        scene_encoder=DINOv2Encoder(dinov2),
        local_video_encoder=X3DFeatureEncoder.load_pretrained_x3d_s(
            output_dim=config.video_dim, input_fps=config.fps
        ),
        class_text_embeddings=prototypes,
    ).to(device)
    train_criterion = SkeletonFutureLoss(
        grounding_weight=args.grounding_weight,
        teacher_fps=args.teacher_fps,
    ).to(device)
    val_criterion = SkeletonFutureLoss(
        grounding_weight=args.grounding_weight if val_targets is not None else 0.0,
        teacher_fps=args.teacher_fps,
    ).to(device)

    x3d_parameters = [
        parameter for parameter in model.local_video_encoder.parameters() if parameter.requires_grad
    ]
    x3d_ids = {id(parameter) for parameter in x3d_parameters}
    main_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in x3d_ids
    ]
    optimizer = torch.optim.AdamW(
        (
            {"params": main_parameters, "lr": args.lr},
            {"params": x3d_parameters, "lr": args.x3d_lr},
        ),
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    argument_record = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    argument_record.update(
        {
            "label_mapping_sha256": mapping_sha256,
            "prototype_sha256": file_sha256(args.prototypes),
            "prototype_metadata": prototype_metadata,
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
        }
    )
    start_epoch = 0
    best_top1 = -1.0
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise TypeError("checkpoint must contain a dictionary")
        _validate_resume_arguments(checkpoint, argument_record)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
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
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(
        json.dumps(argument_record, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "device": str(device),
                "train_samples": len(train_dataset),
                "val_samples": len(val_dataset),
                "train_preflight_rejected": train_rejected,
                "val_preflight_rejected": val_rejected,
                "grounding": train_targets is not None and args.grounding_weight > 0,
                "train_grounding_samples": sum(
                    interaction_target_key(sample) in (train_targets or {})
                    for sample in train_samples
                ),
                "train_grounding_valid_frames": sum(
                    int(target["valid"].sum()) for target in (train_targets or {}).values()
                ),
            },
            ensure_ascii=False,
        )
    )
    for epoch in range(start_epoch, args.epochs):
        train_metrics = run_epoch(
            model,
            train_criterion,
            train_loader,
            device,
            optimizer=optimizer,
            grad_clip=args.grad_clip,
            max_batches=args.max_batches,
        )
        val_metrics = run_epoch(
            model,
            val_criterion,
            val_loader,
            device,
            max_batches=args.max_batches,
        )
        scheduler.step()
        is_best = val_metrics["top1"] > best_top1
        best_top1 = max(best_top1, val_metrics["top1"])
        _save_checkpoint(
            args.output_dir / "latest.pt",
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_top1=best_top1,
            arguments=argument_record,
        )
        if is_best:
            _save_checkpoint(
                args.output_dir / "best.pt",
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_top1=best_top1,
                arguments=argument_record,
            )
        print(
            json.dumps(
                {"epoch": epoch, "train": train_metrics, "val": val_metrics},
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
