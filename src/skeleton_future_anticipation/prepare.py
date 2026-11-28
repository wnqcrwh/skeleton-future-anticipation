from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import warnings
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from .config import SkeletonFutureConfig
from .ego_exo4d import (
    INTERACTION_TARGET_FORMAT_VERSION,
    PROTOTYPE_FORMAT_VERSION,
    REQUIRED_HORIZONS,
    USABLE_ANNOTATION_MANIFEST_FORMAT_VERSION,
    CorePreflightContract,
    EgoExo4DAnnotationSample,
    annotation_key,
    build_action_text_prototypes,
    build_annotation_groups,
    build_annotation_sample_manifest,
    build_anticipation_windows,
    build_exo_spatial_transform,
    build_observation_timestamps,
    build_sample_manifest,
    calibration_manifest_sha256,
    detections_to_patch_targets,
    file_sha256,
    interaction_target_key,
    load_egopose_2d,
    load_interaction_target_artifact,
    load_keystep_segments,
    load_label_descriptions,
    load_label_mapping,
    load_observation_pose,
    load_observation_pose_coverage,
    load_take_streams,
    load_usable_annotation_manifest,
    observation_pose_passes,
    observation_pose_quality,
    read_video_frames,
    stable_text_detections,
)
from .spatial import (
    DEFAULT_SPATIAL_FRAME_CONTRACT,
    ExoSpatialTransform,
    SpatialFrameContract,
    load_exo_camera_calibration,
    patch_valid_mask,
)
from .temporal import scout_frame_indices
from .training import select_device

TEXT_MODEL = "sentence-transformers/all-mpnet-base-v2"
TEXT_REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"
DETECTOR_MODEL = "IDEA-Research/grounding-dino-tiny"
DETECTOR_REVISION = "a2bb814"


def _atomic_torch_save(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _validate_mapping_stage(path: Path, *, expected_stage: str) -> dict[str, Any]:
    metadata_path = path.with_suffix(path.suffix + ".metadata.json")
    if not metadata_path.is_file():
        raise ValueError("mapping metadata is required")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        metadata.get("stage") != expected_stage
        or metadata.get("source_split") != "train"
        or metadata.get("mapping_sha256") != file_sha256(path)
    ):
        raise ValueError(f"mapping is not a valid {expected_stage} artifact")
    return metadata


def _validate_candidate_mapping(
    path: Path, *, train_annotations: Path | None = None
) -> dict[str, Any]:
    metadata = _validate_mapping_stage(path, expected_stage="raw_candidate_pruning")
    if train_annotations is not None and metadata.get("train_annotations_sha256") != file_sha256(
        train_annotations
    ):
        raise ValueError("candidate mapping was generated from different train annotations")
    return metadata


def _validate_final_mapping(path: Path) -> dict[str, Any]:
    metadata = _validate_mapping_stage(path, expected_stage="final_usable_vocabulary")
    contract = CorePreflightContract.from_mapping(metadata.get("preflight_contract", {}))
    if metadata.get("num_classes") != len(load_label_mapping(path)):
        raise ValueError("final mapping class count does not match its metadata")
    calibration_hash = metadata.get("calibration_manifest_sha256")
    if not isinstance(calibration_hash, str) or len(calibration_hash) != 64:
        raise ValueError("final mapping calibration provenance is missing")
    spatial_contract = SpatialFrameContract.from_mapping(
        metadata.get("spatial_frame_contract", {})
    )
    if spatial_contract != DEFAULT_SPATIAL_FRAME_CONTRACT:
        raise ValueError("final mapping spatial frame contract is unsupported")
    contract_dict = contract.to_dict()
    if metadata.get("preflight_contract") != contract_dict or any(
        metadata.get(name) != value for name, value in contract_dict.items()
    ):
        raise ValueError("final mapping preflight contract is not canonical")
    return metadata


def _preflight_contract(
    args: argparse.Namespace, config: SkeletonFutureConfig
) -> CorePreflightContract:
    return CorePreflightContract(
        required_horizons=REQUIRED_HORIZONS,
        observation_frames=config.observation_frames,
        model_fps=float(config.fps),
        source_pose_fps=float(args.source_pose_fps),
        pose_filter_mode=args.pose_filter_mode,
        min_observation_frame_coverage=float(args.min_observation_frame_coverage),
        min_observation_joint_coverage=float(args.min_observation_joint_coverage),
        part_thresholds=_parse_part_thresholds(args.part_threshold),
        min_usable_annotation_count=args.min_count,
    )


def _write_usable_manifest(
    path: Path,
    *,
    split: str,
    mapping_path: Path,
    annotations_path: Path,
    takes_path: Path,
    contract: CorePreflightContract,
    samples: Sequence[EgoExo4DAnnotationSample],
    step_to_label: dict[int, int] | None = None,
) -> None:
    entries = [
        {
            "annotation_key": annotation_key(item.group.segment),
            "take_uid": item.group.segment.take_uid,
            "step_unique_id": item.group.segment.step_unique_id,
            "label_id": (
                item.group.segment.target_id
                if step_to_label is None
                else step_to_label[item.group.segment.step_unique_id]
            ),
            "tracked_pose_path": None,
            "pose_track_key": None,
            "tracked_pose_sha256": None,
        }
        for item in sorted(samples, key=lambda item: annotation_key(item.group.segment))
    ]
    artifact = {
        "metadata": {
            "format_version": USABLE_ANNOTATION_MANIFEST_FORMAT_VERSION,
            "stage": "fixed_usable_annotation_manifest",
            "split": split,
            "mapping_sha256": file_sha256(mapping_path),
            "annotations_sha256": file_sha256(annotations_path),
            "takes_sha256": file_sha256(takes_path),
            "calibration_manifest_sha256": calibration_manifest_sha256(samples),
            "preflight_contract": contract.to_dict(),
            "spatial_frame_contract": DEFAULT_SPATIAL_FRAME_CONTRACT.to_dict(),
            "num_annotations": len(entries),
        },
        "entries": entries,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")


def _require_visual_inputs_for_samples(
    samples: Sequence[EgoExo4DAnnotationSample],
) -> None:
    """Require visual inputs only after pose-qualified class pruning."""

    samples_by_take = {
        item.group.segment.take_uid: item.horizons[0]
        for item in samples
        if item.horizons
    }
    missing: list[str] = []
    for take_uid, sample in sorted(samples_by_take.items()):
        required = [("exo RGB", sample.exo_video)]
        if sample.exo_calibration is None:
            missing.append(f"{take_uid}: exo calibration path")
        else:
            required.append(("exo calibration", sample.exo_calibration))
        missing.extend(
            f"{take_uid}: {name} ({path})" for name, path in required if not path.is_file()
        )
    if missing:
        preview = "\n".join(missing[:20])
        suffix = f"\n... and {len(missing) - 20} more" if len(missing) > 20 else ""
        raise FileNotFoundError(f"pose-qualified visual inputs are incomplete:\n{preview}{suffix}")
    for sample in samples_by_take.values():
        load_exo_camera_calibration(
            sample.exo_calibration,
            0,
            sample.exo_camera,
        )


def _encode_text(
    texts: Sequence[str],
    *,
    model_id: str,
    revision: str,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as error:
        raise RuntimeError("Install requirements.txt before generating text prototypes") from error
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModel.from_pretrained(model_id, revision=revision).to(device).eval()
    embeddings = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer(
                list(texts[start : start + batch_size]),
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            hidden = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"][..., None].to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            embeddings.append(F.normalize(pooled, dim=-1).cpu())
    return torch.cat(embeddings)


class GroundingDinoDetector:
    def __init__(
        self,
        model_id: str,
        revision: str,
        device: torch.device,
        *,
        box_threshold: float,
        text_threshold: float,
    ) -> None:
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as error:
            raise RuntimeError(
                "Install requirements.txt before generating object targets"
            ) from error
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(model_id, revision=revision)
            .to(device)
            .eval()
        )
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold

    def __call__(self, frames: torch.Tensor, prompts: Sequence[str]) -> Sequence[torch.Tensor]:
        text = [list(prompts) for _ in range(frames.shape[0])]
        inputs = self.processor(
            images=[frame for frame in frames],
            text=text,
            do_rescale=False,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[frames.shape[-2:] for _ in range(frames.shape[0])],
        )
        return [
            torch.cat((result["boxes"], result["scores"][:, None]), dim=1).cpu()
            for result in results
        ]


def _prototype_command(args: argparse.Namespace) -> None:
    _validate_final_mapping(args.label_mapping)
    device = select_device(args.device)
    descriptions = load_label_descriptions(args.label_mapping)

    def encode(texts: Sequence[str]) -> torch.Tensor:
        return _encode_text(
            texts,
            model_id=args.model,
            revision=args.revision,
            device=device,
            batch_size=args.batch_size,
        )

    prototypes = build_action_text_prototypes(
        descriptions, encode, prompt_template=args.prompt_template
    )
    _atomic_torch_save(
        {
            "prototypes": prototypes,
            "metadata": {
                "format_version": PROTOTYPE_FORMAT_VERSION,
                "model": args.model,
                "revision": args.revision,
                "pooling": "attention-mask mean pooling, L2 normalized",
                "prompt_template": args.prompt_template,
                "num_classes": prototypes.shape[0],
                "semantic_dim": prototypes.shape[1],
                "mapping_sha256": file_sha256(args.label_mapping),
            },
        },
        args.output,
    )
    print(json.dumps({"output": str(args.output), "shape": list(prototypes.shape)}))


def _prototype_audit_command(args: argparse.Namespace) -> None:
    """Audit final train prototypes before considering a context prototype bank."""

    mapping_metadata = _validate_final_mapping(args.label_mapping)
    mapping = load_label_mapping(args.label_mapping)
    _, usable_entries = load_usable_annotation_manifest(
        args.train_usable_manifest,
        expected_split="train",
        expected_mapping_sha256=file_sha256(args.label_mapping),
        expected_annotations_sha256=file_sha256(args.train_annotations),
        expected_contract=CorePreflightContract.from_mapping(
            mapping_metadata["preflight_contract"]
        ),
    )
    usable_by_key = {entry.annotation_key: entry for entry in usable_entries}
    descriptions = load_label_descriptions(args.label_mapping)
    artifact = torch.load(args.prototypes, map_location="cpu", weights_only=True)
    prototypes = artifact.get("prototypes") if isinstance(artifact, dict) else None
    if not isinstance(prototypes, torch.Tensor) or prototypes.ndim != 2:
        raise ValueError("prototype artifact must contain a [classes,dim] tensor")
    if prototypes.shape[0] != len(mapping):
        raise ValueError("prototype count does not match final mapping")
    prototypes = F.normalize(prototypes.float(), dim=-1)
    similarity = prototypes @ prototypes.T
    segments = load_keystep_segments(
        args.train_annotations, label_mapping=mapping, skip_invalid=True
    )
    scenario_counts: defaultdict[int, Counter[str]] = defaultdict(Counter)
    names_to_steps: defaultdict[str, set[int]] = defaultdict(set)
    materialized_keys: set[str] = set()
    for segment in segments:
        key = annotation_key(segment)
        entry = usable_by_key.get(key)
        if entry is None:
            continue
        if (
            entry.step_unique_id != segment.step_unique_id
            or entry.label_id != segment.target_id
            or entry.take_uid != segment.take_uid
        ):
            raise ValueError("train usable manifest entry does not match raw annotation")
        if key in materialized_keys:
            continue
        materialized_keys.add(key)
        scenario_counts[segment.step_unique_id][segment.scenario] += 1
        names_to_steps[segment.step_name.strip().casefold()].add(segment.step_unique_id)
    if materialized_keys != set(usable_by_key):
        raise ValueError("not every train usable manifest entry materialized for prototype audit")
    inverse_mapping = {label_id: step_id for step_id, label_id in mapping.items()}

    def collision_pairs(threshold: float) -> list[dict[str, Any]]:
        indices = (torch.triu(similarity, diagonal=1) > threshold).nonzero()
        return [
            {
                "label_id_a": int(left),
                "label_id_b": int(right),
                "step_unique_id_a": inverse_mapping[int(left)],
                "step_unique_id_b": inverse_mapping[int(right)],
                "cosine": float(similarity[left, right]),
            }
            for left, right in indices.tolist()
        ]

    report = {
        "mapping_sha256": file_sha256(args.label_mapping),
        "train_usable_manifest_sha256": file_sha256(args.train_usable_manifest),
        "prototype_mapping_sha256": artifact.get("metadata", {}).get("mapping_sha256"),
        "exact_duplicate_step_name_groups": [
            {"step_name": name, "step_unique_ids": sorted(step_ids)}
            for name, step_ids in sorted(names_to_steps.items())
            if len(step_ids) > 1
        ],
        "same_step_name_across_distinct_step_unique_id": sum(
            len(step_ids) > 1 for step_ids in names_to_steps.values()
        ),
        "prototype_cosine_gt_0_99": collision_pairs(0.99),
        "prototype_cosine_gt_0_995": collision_pairs(0.995),
        "scenario_distribution_per_class": {
            str(label_id): dict(scenario_counts[inverse_mapping[label_id]])
            for label_id in range(len(mapping))
        },
        "step_names": {
            str(label_id): list(descriptions[label_id]) for label_id in range(len(mapping))
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "classes": len(mapping)}))


def _label_mapping_command(args: argparse.Namespace) -> None:
    counts: Counter[int] = Counter()
    names: defaultdict[int, Counter[str]] = defaultdict(Counter)
    scenarios: defaultdict[int, Counter[str]] = defaultdict(Counter)
    seen_annotations: set[str] = set()
    for segment in load_keystep_segments(args.train_annotations, skip_invalid=True):
        key = annotation_key(segment)
        if key in seen_annotations:
            continue
        seen_annotations.add(key)
        counts[segment.step_unique_id] += 1
        names[segment.step_unique_id][segment.step_name] += 1
        scenarios[segment.step_unique_id][segment.scenario] += 1

    selected = sorted(step_id for step_id, count in counts.items() if count >= args.min_count)
    if not selected:
        raise ValueError("no training labels meet min_count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "candidate_label_id",
                "label_id",
                "step_unique_id",
                "step_name",
                "scenario_name",
                "raw_count",
            ),
        )
        writer.writeheader()
        for label_id, step_id in enumerate(selected):
            writer.writerow(
                {
                    "candidate_label_id": label_id,
                    "label_id": label_id,
                    "step_unique_id": step_id,
                    "step_name": names[step_id].most_common(1)[0][0],
                    "scenario_name": scenarios[step_id].most_common(1)[0][0],
                    "raw_count": counts[step_id],
                }
            )
    metadata = {
        "source": "observed_training_labels",
        "stage": "raw_candidate_pruning",
        "source_split": "train",
        "train_annotations": str(args.train_annotations),
        "train_annotations_sha256": file_sha256(args.train_annotations),
        "mapping_sha256": file_sha256(args.output),
        "min_count": args.min_count,
        "min_raw_count": args.min_count,
        "num_classes": len(selected),
        "label_order": "ascending step_unique_id",
    }
    args.output.with_suffix(args.output.suffix + ".metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output), "num_classes": len(selected)}))


def _quantile_summary(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    if not rows:
        return {}
    names = [name for name in rows[0] if name.endswith("coverage") or name.startswith("mean_")]
    quantiles = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90)
    labels = ("p05", "p10", "p25", "median", "p75", "p90")
    return {
        name: {
            label: float(torch.quantile(torch.tensor([row[name] for row in rows]), quantile))
            for label, quantile in zip(labels, quantiles, strict=True)
        }
        for name in names
    }


def _pose_preflight(
    samples: Sequence[EgoExo4DAnnotationSample],
    *,
    observation_frames: int,
    model_fps: float,
    source_pose_fps: float,
    filter_mode: str,
    min_frame_coverage: float,
    min_joint_coverage: float,
    part_thresholds: dict[str, float] | None,
) -> tuple[list[EgoExo4DAnnotationSample], list[dict[str, Any]], Counter[str]]:
    qualified: list[EgoExo4DAnnotationSample] = []
    audit_rows: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    for item in samples:
        passes = []
        for sample in item.horizons:
            try:
                pose = load_observation_pose_coverage(
                    sample,
                    num_frames=observation_frames,
                    model_fps=model_fps,
                    source_pose_fps=source_pose_fps,
                )
                quality = observation_pose_quality(pose)
                passed = observation_pose_passes(
                    pose,
                    mode=filter_mode,
                    min_frame_coverage=min_frame_coverage,
                    min_joint_coverage=min_joint_coverage,
                    part_thresholds=part_thresholds,
                )
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                quality = {
                    "frame_any_joint_coverage": 0.0,
                    "overall_joint_coverage": 0.0,
                    "bilateral_hip_coverage": 0.0,
                    "bilateral_shoulder_coverage": 0.0,
                    "root_support_coverage": 0.0,
                    "torso_coverage": 0.0,
                    "left_arm_chain_coverage": 0.0,
                    "right_arm_chain_coverage": 0.0,
                    "left_leg_chain_coverage": 0.0,
                    "right_leg_chain_coverage": 0.0,
                    "left_wrist_coverage": 0.0,
                    "right_wrist_coverage": 0.0,
                    "mean_valid_parts_per_frame": 0.0,
                }
                passed = False
            audit_rows.append(
                {
                    "annotation_key": annotation_key(item.group.segment),
                    "take_uid": item.group.segment.take_uid,
                    "step_unique_id": item.group.segment.step_unique_id,
                    "horizon": sample.window.horizon,
                    "passed": passed,
                    **quality,
                }
            )
            passes.append(passed)
        if len(passes) == len(REQUIRED_HORIZONS) and all(passes):
            qualified.append(item)
        else:
            rejected["not_4_of_4_raw_pose_qualified"] += 1
    return qualified, audit_rows, rejected


def _formal_spatial_preflight(
    samples: Sequence[EgoExo4DAnnotationSample],
    contract: CorePreflightContract,
) -> tuple[list[EgoExo4DAnnotationSample], Counter[str]]:
    """Require formal model-space pose and exact RGB for all four horizons."""

    usable: list[EgoExo4DAnnotationSample] = []
    rejected: Counter[str] = Counter()
    for item in samples:
        spatial_pose_passes = []
        for sample in item.horizons:
            try:
                pose = load_observation_pose(
                    sample,
                    num_frames=contract.observation_frames,
                    model_fps=contract.model_fps,
                    source_pose_fps=contract.source_pose_fps,
                )
                passed = observation_pose_passes(
                    pose,
                    mode=contract.pose_filter_mode,
                    min_frame_coverage=contract.min_observation_frame_coverage,
                    min_joint_coverage=contract.min_observation_joint_coverage,
                    part_thresholds=contract.part_thresholds,
                )
            except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError):
                passed = False
            spatial_pose_passes.append(passed)
        if len(spatial_pose_passes) != len(REQUIRED_HORIZONS) or not all(
            spatial_pose_passes
        ):
            rejected["not_4_of_4_spatial_pose_usable"] += 1
            continue

        decoded = []
        for sample in item.horizons:
            try:
                timestamps = build_observation_timestamps(
                    sample.window,
                    num_frames=contract.observation_frames,
                    fps=contract.model_fps,
                )
                frames, valid = read_video_frames(sample.exo_video, timestamps)
                build_exo_spatial_transform(
                    sample,
                    timestamps[0],
                    source_fps=contract.source_pose_fps,
                ).transform_frames(frames)
                passed = bool(valid.all())
            except (OSError, RuntimeError, TypeError, ValueError):
                passed = False
            decoded.append(passed)
        if len(decoded) == len(REQUIRED_HORIZONS) and all(decoded):
            usable.append(item)
        else:
            rejected["not_4_of_4_rgb_decodable"] += 1
    return usable, rejected


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _parse_part_thresholds(values: Sequence[str]) -> dict[str, float] | None:
    if not values:
        return None
    thresholds: dict[str, float] = {}
    for value in values:
        name, separator, raw_threshold = value.partition("=")
        if not separator or not name:
            raise ValueError("part thresholds must use METRIC=VALUE")
        threshold = float(raw_threshold)
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("part thresholds must be finite values in [0,1]")
        thresholds[name] = threshold
    return thresholds


def _select_takes_command(args: argparse.Namespace) -> None:
    """Run pose-only 4/4 preflight and emit audit-driven candidate takes."""

    _validate_candidate_mapping(
        args.label_mapping,
        train_annotations=args.data_root / "annotations/keystep_train.json",
    )
    mapping = load_label_mapping(args.label_mapping)
    config = SkeletonFutureConfig(num_classes=len(mapping))
    streams = load_take_streams(args.data_root / "takes.json")
    horizons = tuple(sorted(float(value) for value in args.horizons))
    if horizons != REQUIRED_HORIZONS:
        warnings.warn(
            "non-production diagnostic selection does not create a usable vocabulary; "
            f"production requires {REQUIRED_HORIZONS}",
            stacklevel=2,
        )
        diagnostic_report: dict[str, Any] = {"splits": {}}
        for split in args.splits:
            annotations = args.data_root / f"annotations/keystep_{split}.json"
            segments = load_keystep_segments(annotations, label_mapping=mapping, skip_invalid=True)
            samples = build_sample_manifest(
                build_anticipation_windows(
                    segments,
                    observation_seconds=config.observation_frames / config.fps,
                    horizons=horizons,
                ),
                streams,
                data_root=args.data_root,
                body_pose_dir=args.data_root / f"annotations/ego_pose/{split}/body/annotation",
                camera_pose_dir=args.data_root / f"annotations/ego_pose/{split}/camera_pose",
                require_pose=True,
            )
            selected = set()
            for sample in samples:
                try:
                    pose = load_observation_pose_coverage(
                        sample,
                        num_frames=config.observation_frames,
                        model_fps=config.fps,
                        source_pose_fps=args.source_pose_fps,
                    )
                    if observation_pose_passes(
                        pose,
                        min_frame_coverage=args.min_observation_frame_coverage,
                        min_joint_coverage=args.min_observation_joint_coverage,
                    ):
                        selected.add(sample.window.segment.take_uid)
                except (OSError, TypeError, ValueError, json.JSONDecodeError):
                    pass
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / f"{split}_take_uids.txt").write_text(
                "\n".join(sorted(selected)) + "\n", encoding="utf-8"
            )
            diagnostic_report["splits"][split] = {
                "takes_with_pose_files": len(
                    {sample.window.segment.take_uid for sample in samples}
                ),
                "selected_takes": len(selected),
            }
        (args.output_dir / "take_selection.json").write_text(
            json.dumps(diagnostic_report, indent=2), encoding="utf-8"
        )
        return
    part_thresholds = _parse_part_thresholds(args.part_threshold)
    if args.pose_filter_mode == "part-aware" and not part_thresholds:
        raise ValueError("part-aware mode requires audit-derived --part-threshold values")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "mapping_sha256": file_sha256(args.label_mapping),
        "takes_sha256": file_sha256(args.data_root / "takes.json"),
        "horizons": list(REQUIRED_HORIZONS),
        "observation_frames": config.observation_frames,
        "model_fps": float(config.fps),
        "source_pose_fps": float(args.source_pose_fps),
        "min_observation_frame_coverage": float(args.min_observation_frame_coverage),
        "min_observation_joint_coverage": float(args.min_observation_joint_coverage),
        "pose_filter_mode": args.pose_filter_mode,
        "part_thresholds": part_thresholds,
        "splits": {},
    }

    if "train" not in args.splits:
        raise ValueError("pose preflight must include train so validation cannot select classes")
    ordered_splits = ("train", *(split for split in args.splits if split != "train"))
    train_allowed_step_ids: set[int] | None = None
    for split in ordered_splits:
        annotations = args.data_root / f"annotations/keystep_{split}.json"
        body_pose_dir = args.data_root / f"annotations/ego_pose/{split}/body/annotation"
        camera_pose_dir = args.data_root / f"annotations/ego_pose/{split}/camera_pose"
        segments = load_keystep_segments(annotations, label_mapping=mapping, skip_invalid=True)
        windows = build_anticipation_windows(
            segments,
            observation_seconds=config.observation_frames / config.fps,
            horizons=REQUIRED_HORIZONS,
        )
        groups = build_annotation_groups(windows)
        samples = build_annotation_sample_manifest(
            groups,
            streams,
            data_root=args.data_root,
            body_pose_dir=body_pose_dir,
            camera_pose_dir=camera_pose_dir,
            require_pose=True,
        )
        candidate_takes = {sample.group.segment.take_uid for sample in samples}
        qualified, audit_rows, rejected = _pose_preflight(
            samples,
            observation_frames=config.observation_frames,
            model_fps=config.fps,
            source_pose_fps=args.source_pose_fps,
            filter_mode=args.pose_filter_mode,
            min_frame_coverage=args.min_observation_frame_coverage,
            min_joint_coverage=args.min_observation_joint_coverage,
            part_thresholds=part_thresholds,
        )
        if split == "train":
            pose_counts = Counter(item.group.segment.step_unique_id for item in qualified)
            train_allowed_step_ids = {
                step_id for step_id, count in pose_counts.items() if count >= args.min_count
            }
        if train_allowed_step_ids is None:
            raise ValueError("train must be processed before validation")
        qualified = [
            item
            for item in qualified
            if item.group.segment.step_unique_id in train_allowed_step_ids
        ]
        selected_takes = {item.group.segment.take_uid for item in qualified}

        selected = sorted(selected_takes)
        if not selected:
            raise ValueError(f"no {split} take passes the observation-pose preflight")
        output = args.output_dir / (
            "candidate_take_uids.txt" if split == "train" else "val_candidate_take_uids.txt"
        )
        output.write_text("\n".join(selected) + "\n", encoding="utf-8")
        audit_output = args.output_dir / f"pose_quality_audit_{split}.csv"
        _write_csv(audit_output, audit_rows, tuple(audit_rows[0]) if audit_rows else ())
        summary_output = args.output_dir / f"pose_quality_summary_{split}.json"
        summary_output.write_text(
            json.dumps(_quantile_summary(audit_rows), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if split == "train":
            stats_rows = [
                {
                    "step_unique_id": step_id,
                    "pose_qualified_count": count,
                    "retained": step_id in train_allowed_step_ids,
                }
                for step_id, count in sorted(pose_counts.items())
            ]
            _write_csv(
                args.output_dir / "pose_qualified_class_stats.csv",
                stats_rows,
                ("step_unique_id", "pose_qualified_count", "retained"),
            )
        report["splits"][split] = {
            "annotations_sha256": file_sha256(annotations),
            "mapped_segments": len(segments),
            "candidate_windows": len(windows),
            "candidate_annotation_groups": len(groups),
            "takes_with_pose_files": len(candidate_takes),
            "pose_qualified_annotations": len(qualified),
            "selected_takes": len(selected),
            "rejected": dict(rejected),
            "audit": str(audit_output),
            "summary": str(summary_output),
            "output": str(output),
        }

    metadata = args.output_dir / "take_selection.json"
    metadata.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"metadata": str(metadata), **report["splits"]}, ensure_ascii=False))


def _final_mapping_command(args: argparse.Namespace) -> None:
    """Build the train-only vocabulary from exact 4/4 RGB+pose usable annotations."""

    _validate_candidate_mapping(
        args.candidate_label_mapping, train_annotations=args.train_annotations
    )
    candidate_mapping = load_label_mapping(args.candidate_label_mapping)
    config = SkeletonFutureConfig(num_classes=len(candidate_mapping))
    contract = _preflight_contract(args, config)
    streams = load_take_streams(args.takes)
    segments = load_keystep_segments(
        args.train_annotations, label_mapping=candidate_mapping, skip_invalid=True
    )
    raw_counts = Counter(
        segment.step_unique_id
        for segment in {annotation_key(segment): segment for segment in segments}.values()
    )
    windows = build_anticipation_windows(
        segments,
        observation_seconds=config.observation_frames / config.fps,
        horizons=REQUIRED_HORIZONS,
    )
    groups = build_annotation_groups(windows)
    samples = build_annotation_sample_manifest(
        groups,
        streams,
        data_root=args.data_root,
        body_pose_dir=args.train_body_pose_dir,
        camera_pose_dir=args.train_camera_pose_dir,
        require_pose=True,
    )
    pose_qualified, _, rejected = _pose_preflight(
        samples,
        observation_frames=contract.observation_frames,
        model_fps=contract.model_fps,
        source_pose_fps=contract.source_pose_fps,
        filter_mode=contract.pose_filter_mode,
        min_frame_coverage=contract.min_observation_frame_coverage,
        min_joint_coverage=contract.min_observation_joint_coverage,
        part_thresholds=contract.part_thresholds,
    )
    pose_counts = Counter(item.group.segment.step_unique_id for item in pose_qualified)
    retained_pose_step_ids = {
        step_id
        for step_id, count in pose_counts.items()
        if count >= contract.min_usable_annotation_count
    }
    if not retained_pose_step_ids:
        raise ValueError("no class has enough 4/4 pose-qualified train annotations")
    pose_qualified = [
        item
        for item in pose_qualified
        if item.group.segment.step_unique_id in retained_pose_step_ids
    ]
    _require_visual_inputs_for_samples(pose_qualified)
    usable, formal_rejected = _formal_spatial_preflight(pose_qualified, contract)
    rejected.update(formal_rejected)

    usable_counts = Counter(item.group.segment.step_unique_id for item in usable)
    selected = sorted(
        step_id
        for step_id, count in usable_counts.items()
        if count >= contract.min_usable_annotation_count
    )
    if not selected:
        raise ValueError("no class has enough 4/4 RGB+pose usable train annotations")
    names: defaultdict[int, Counter[str]] = defaultdict(Counter)
    scenarios: defaultdict[int, Counter[str]] = defaultdict(Counter)
    takes: defaultdict[int, set[str]] = defaultdict(set)
    for item in usable:
        segment = item.group.segment
        names[segment.step_unique_id][segment.step_name] += 1
        scenarios[segment.step_unique_id][segment.scenario] += 1
        takes[segment.step_unique_id].add(segment.take_uid)
    rows = [
        {
            "label_id": label_id,
            "step_unique_id": step_id,
            "step_name": names[step_id].most_common(1)[0][0],
            "scenario_name": scenarios[step_id].most_common(1)[0][0],
            "raw_count": raw_counts[step_id],
            "pose_qualified_count": pose_counts[step_id],
            "usable_annotation_count": usable_counts[step_id],
            "unique_train_takes": len(takes[step_id]),
        }
        for label_id, step_id in enumerate(selected)
    ]
    _write_csv(args.output, rows, tuple(rows[0]))
    selected_set = set(selected)
    final_usable = [
        item for item in usable if item.group.segment.step_unique_id in selected_set
    ]
    final_step_to_label = {step_id: label_id for label_id, step_id in enumerate(selected)}
    metadata = {
        "stage": "final_usable_vocabulary",
        "source_split": "train",
        "candidate_mapping_sha256": file_sha256(args.candidate_label_mapping),
        "train_annotations_sha256": file_sha256(args.train_annotations),
        "takes_sha256": file_sha256(args.takes),
        "calibration_manifest_sha256": calibration_manifest_sha256(final_usable),
        "preflight_contract": contract.to_dict(),
        "spatial_frame_contract": DEFAULT_SPATIAL_FRAME_CONTRACT.to_dict(),
        **contract.to_dict(),
        "mapping_sha256": file_sha256(args.output),
        "num_classes": len(rows),
        "rejected": dict(rejected),
    }
    args.output.with_suffix(args.output.suffix + ".metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    stats_path = args.output.parent / "final_train_annotation_stats.csv"
    _write_csv(stats_path, rows, tuple(rows[0]))
    manifest_path = args.train_usable_manifest_output or (
        args.output.parent / "final_train_usable_annotations.json"
    )
    _write_usable_manifest(
        manifest_path,
        split="train",
        mapping_path=args.output,
        annotations_path=args.train_annotations,
        takes_path=args.takes,
        contract=contract,
        samples=final_usable,
        step_to_label=final_step_to_label,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "train_usable_manifest": str(manifest_path),
                "num_classes": len(rows),
                "usable_annotations": len(final_usable),
            }
        )
    )


def _validation_manifest_command(args: argparse.Namespace) -> None:
    """Freeze validation annotations under the final train preflight contract."""

    mapping_metadata = _validate_final_mapping(args.label_mapping)
    mapping = load_label_mapping(args.label_mapping)
    contract = CorePreflightContract.from_mapping(mapping_metadata["preflight_contract"])
    config = SkeletonFutureConfig(num_classes=len(mapping))
    if (
        config.observation_frames != contract.observation_frames
        or float(config.fps) != contract.model_fps
    ):
        raise ValueError("current model geometry does not match the final mapping contract")
    segments = load_keystep_segments(
        args.val_annotations, label_mapping=mapping, skip_invalid=True
    )
    groups = build_annotation_groups(
        build_anticipation_windows(
            segments,
            observation_seconds=contract.observation_frames / contract.model_fps,
            horizons=contract.required_horizons,
        )
    )
    streams = load_take_streams(args.takes)
    samples = build_annotation_sample_manifest(
        groups,
        streams,
        data_root=args.data_root,
        body_pose_dir=args.val_body_pose_dir,
        camera_pose_dir=args.val_camera_pose_dir,
        require_pose=True,
    )
    pose_qualified, _, rejected = _pose_preflight(
        samples,
        observation_frames=contract.observation_frames,
        model_fps=contract.model_fps,
        source_pose_fps=contract.source_pose_fps,
        filter_mode=contract.pose_filter_mode,
        min_frame_coverage=contract.min_observation_frame_coverage,
        min_joint_coverage=contract.min_observation_joint_coverage,
        part_thresholds=contract.part_thresholds,
    )
    _require_visual_inputs_for_samples(pose_qualified)
    usable, formal_rejected = _formal_spatial_preflight(pose_qualified, contract)
    rejected.update(formal_rejected)
    if not usable:
        raise ValueError("no validation annotation satisfies the final preflight contract")
    _write_usable_manifest(
        args.output,
        split="val",
        mapping_path=args.label_mapping,
        annotations_path=args.val_annotations,
        takes_path=args.takes,
        contract=contract,
        samples=usable,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "usable_annotations": len(usable),
                "rejected": dict(rejected),
            }
        )
    )


def _load_prompts(path: Path) -> dict[int, tuple[str, ...]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("object prompts must be a JSON object keyed by label_id")
    result = {}
    for raw_label, raw_prompts in payload.items():
        prompts = (raw_prompts,) if isinstance(raw_prompts, str) else tuple(raw_prompts)
        if not all(isinstance(prompt, str) and prompt.strip() for prompt in prompts):
            raise ValueError("every object prompt must be a non-empty string")
        result[int(raw_label)] = prompts
    return result


def _save_preview(
    directory: Path,
    sample_key: str,
    frames: torch.Tensor,
    detections: Sequence[torch.Tensor],
    min_confidence: float,
) -> None:
    from torchvision.io import write_png
    from torchvision.utils import draw_bounding_boxes

    directory.mkdir(parents=True, exist_ok=True)
    stem = sample_key.replace("|", "_").replace("/", "_")
    for index, (frame, detected) in enumerate(zip(frames, detections)):
        keep = detected[:, 4] >= min_confidence
        boxes = detected[keep, :4]
        labels = [f"{score:.2f}" for score in detected[keep, 4].tolist()]
        image = frame.mul(255).round().clamp(0, 255).to(torch.uint8)
        if boxes.shape[0]:
            image = draw_bounding_boxes(image, boxes, labels=labels, colors="red", width=2)
        write_png(image.cpu(), directory / f"{stem}_{index}.png")


def _target_command(args: argparse.Namespace) -> None:
    device = select_device(args.device)
    mapping = load_label_mapping(args.label_mapping)
    mapping_metadata = _validate_final_mapping(args.label_mapping)
    contract = CorePreflightContract.from_mapping(mapping_metadata["preflight_contract"])
    usable_metadata, usable_entries = load_usable_annotation_manifest(
        args.usable_manifest,
        expected_split=args.split,
        expected_mapping_sha256=file_sha256(args.label_mapping),
        expected_annotations_sha256=file_sha256(args.annotations),
        expected_takes_sha256=file_sha256(args.takes),
        expected_contract=contract,
    )
    prompts = _load_prompts(args.object_prompts)
    segments = load_keystep_segments(args.annotations, label_mapping=mapping, skip_invalid=True)
    windows = build_anticipation_windows(
        segments,
        observation_seconds=contract.observation_frames / contract.model_fps,
        horizons=contract.required_horizons,
    )
    groups = build_annotation_groups(windows)
    annotation_samples = build_annotation_sample_manifest(
        groups,
        load_take_streams(args.takes),
        data_root=args.data_root,
        body_pose_dir=args.data_root,
        camera_pose_dir=args.data_root,
        require_pose=False,
    )
    samples_by_key = {
        annotation_key(item.group.segment): item for item in annotation_samples
    }
    usable_groups: list[EgoExo4DAnnotationSample] = []
    for entry in usable_entries:
        item = samples_by_key.get(entry.annotation_key)
        if item is None:
            raise ValueError(f"usable annotation cannot materialize: {entry.annotation_key}")
        segment = item.group.segment
        if (
            segment.take_uid != entry.take_uid
            or segment.step_unique_id != entry.step_unique_id
            or segment.target_id != entry.label_id
        ):
            raise ValueError("usable annotation manifest does not match raw annotations")
        usable_groups.append(item)
    current_calibration_hash = calibration_manifest_sha256(usable_groups)
    if usable_metadata["calibration_manifest_sha256"] != current_calibration_hash:
        raise ValueError("usable annotation manifest calibration provenance has drifted")
    if args.max_samples is not None:
        usable_groups = usable_groups[: args.max_samples]
    samples = [sample for item in usable_groups for sample in item.horizons]
    if not samples:
        raise ValueError("no matching exo videos are downloaded")
    metadata = {
        "detector_model": args.model,
        "detector_revision": args.revision,
        "box_threshold": args.box_threshold,
        "text_threshold": args.text_threshold,
        "min_confidence": args.min_confidence,
        "min_stability_iou": args.min_stability_iou,
        "resize_scale": args.resize_scale,
        "brightness_scale": args.brightness_scale,
        "mapping_sha256": file_sha256(args.label_mapping),
        "usable_manifest_sha256": file_sha256(args.usable_manifest),
        "split": args.split,
        "prompts_sha256": file_sha256(args.object_prompts),
        "annotations_sha256": file_sha256(args.annotations),
        "takes_sha256": file_sha256(args.takes),
        "calibration_manifest_sha256": calibration_manifest_sha256(usable_groups),
        "preflight_contract": contract.to_dict(),
        "spatial_frame_contract": DEFAULT_SPATIAL_FRAME_CONTRACT.to_dict(),
        "observation_frames": contract.observation_frames,
        "model_fps": contract.model_fps,
        "scout_frames": 4,
        "patch_size": 14,
        "horizons": list(contract.required_horizons),
    }
    detector = GroundingDinoDetector(
        args.model,
        args.revision,
        device,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
    )
    targets = {}
    if args.resume and args.output.is_file():
        targets, existing_metadata = load_interaction_target_artifact(args.output)
        if existing_metadata != metadata:
            raise ValueError(
                "existing interaction-target settings differ; choose a new output or regenerate"
            )

    def save_targets() -> None:
        _atomic_torch_save(
            {
                "format_version": INTERACTION_TARGET_FORMAT_VERSION,
                "metadata": metadata,
                "targets": targets,
            },
            args.output,
        )

    generated = 0
    for sample in samples:
        sample_key = interaction_target_key(sample)
        if sample_key in targets:
            continue
        observation_times = build_observation_timestamps(
            sample.window,
            num_frames=contract.observation_frames,
            fps=contract.model_fps,
        )
        indices = scout_frame_indices(contract.observation_frames, 4)
        scout_times = torch.tensor(observation_times, dtype=torch.float64).index_select(0, indices)
        frames, valid = read_video_frames(sample.exo_video, scout_times.tolist())
        if not valid.all():
            raise ValueError(f"missing scout RGB frames for {sample_key}")
        source_image_size = tuple(frames.shape[-2:])
        spatial_transform = build_exo_spatial_transform(
            sample,
            float(scout_times[0]),
            source_fps=contract.source_pose_fps,
        )
        frames = spatial_transform.transform_frames(frames)
        valid_patches = patch_valid_mask(
            spatial_transform.valid_pixel_mask(source_image_size), 14
        )
        sample_prompts = prompts.get(sample.label_id, ())
        if sample_prompts:
            try:
                detections = stable_text_detections(
                    frames,
                    sample_prompts,
                    detector,
                    resize_scale=args.resize_scale,
                    brightness_scale=args.brightness_scale,
                    min_stability_iou=args.min_stability_iou,
                )
            except (OSError, RuntimeError, ValueError):
                detections = tuple(torch.empty(0, 5) for _ in range(frames.shape[0]))
        else:
            detections = tuple(torch.empty(0, 5) for _ in range(frames.shape[0]))
        target = detections_to_patch_targets(
            detections,
            image_size=frames.shape[-2:],
            grid_size=(frames.shape[-2] // 14, frames.shape[-1] // 14),
            min_confidence=args.min_confidence,
            valid_patch_mask=valid_patches,
        )
        target.update(
            {
                "sample_key": sample_key,
                "scout_timestamps": scout_times,
                "prompts": sample_prompts,
                "source": "grounding_dino_soft_consistency",
                "detector_model": args.model,
                "detector_revision": args.revision,
                "min_stability_iou": args.min_stability_iou,
                "min_confidence": args.min_confidence,
            }
        )
        targets[sample_key] = target
        generated += 1
        if args.preview_dir is not None:
            _save_preview(
                args.preview_dir,
                sample_key,
                frames,
                detections,
                args.min_confidence,
            )
        if generated % args.save_every == 0:
            save_targets()
            print(json.dumps({"generated": generated, "saved": len(targets)}))
    save_targets()
    valid_frames = sum(int(target["valid"].sum()) for target in targets.values())
    print(
        json.dumps(
            {
                "output": str(args.output),
                "targets": len(targets),
                "valid_frames": valid_frames,
            }
        )
    )


def _spatial_overlay_audit_command(args: argparse.Namespace) -> None:
    streams = load_take_streams(args.takes)
    body_dir = args.data_root / f"annotations/ego_pose/{args.split}/body/annotation"
    camera_dir = args.data_root / f"annotations/ego_pose/{args.split}/camera_pose"
    candidates: list[tuple[str, int]] = []
    for take_uid, stream in streams.items():
        body_path = body_dir / f"{take_uid}.json"
        camera_path = camera_dir / f"{take_uid}.json"
        calibration = (
            args.data_root / stream.exo_calibration
            if stream.exo_calibration is not None
            else None
        )
        if not (
            body_path.is_file()
            and camera_path.is_file()
            and calibration is not None
            and calibration.is_file()
            and (args.data_root / stream.exo_video).is_file()
        ):
            continue
        payload = json.loads(body_path.read_text(encoding="utf-8"))
        candidates.extend(
            (take_uid, int(frame))
            for frame in payload
            if str(frame).isdigit()
        )
    random.Random(args.seed).shuffle(candidates)
    if not candidates:
        raise FileNotFoundError(
            "no take has complete exo RGB, body/camera pose, and gopro_calibs.csv"
        )
    from torchvision.io import write_png

    args.output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for take_uid, frame_id in candidates:
        if written >= args.max_frames:
            break
        stream = streams[take_uid]
        timestamp = frame_id / args.source_pose_fps
        frames, valid = read_video_frames(
            args.data_root / stream.exo_video,
            (timestamp,),
        )
        if not bool(valid[0]):
            continue
        calibration = load_exo_camera_calibration(
            args.data_root / stream.exo_calibration,
            frame_id,
            stream.best_exo_camera,
        )
        transform = ExoSpatialTransform(calibration)
        frame = transform.transform_frames(frames)[0]
        pose = load_egopose_2d(
            body_dir / f"{take_uid}.json",
            camera_dir / f"{take_uid}.json",
            (timestamp,),
            camera=stream.best_exo_camera,
            source_fps=args.source_pose_fps,
            spatial_transform=transform,
        )
        image = frame.mul(255).round().clamp(0, 255).to(torch.uint8)
        height, width = image.shape[-2:]
        for point in pose.values[0, pose.valid[0], :2]:
            x = round(float((point[0] + 1) * (width - 1) / 2))
            y = round(float((point[1] + 1) * (height - 1) / 2))
            image[:, max(0, y - 3) : y + 4, max(0, x - 3) : x + 4] = image.new_tensor(
                [[[255]], [[32]], [[32]]]
            )
        write_png(image, args.output_dir / f"{take_uid}_{frame_id:06d}.png")
        written += 1
    if written == 0:
        raise ValueError("no complete real frame is available for spatial overlay audit")
    report = {
        "frames": written,
        "seed": args.seed,
        "spatial_frame_contract": DEFAULT_SPATIAL_FRAME_CONTRACT.to_dict(),
        "manual_review_required": True,
    }
    (args.output_dir / "audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output_dir": str(args.output_dir), **report}))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    data_root = os.environ.get("EGOEXO_DATA_ROOT")
    data_root_default = Path(data_root) if data_root else None
    artifacts_dir = Path(os.environ.get("SFA_ARTIFACTS_DIR", "artifacts"))
    parser = argparse.ArgumentParser(description="Prepare fixed training artifacts")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prototypes = subparsers.add_parser("prototypes", help="build fixed action text prototypes")
    prototypes.add_argument("--label-mapping", type=Path, required=True)
    prototypes.add_argument("--output", type=Path, required=True)
    prototypes.add_argument("--model", default=TEXT_MODEL)
    prototypes.add_argument("--revision", default=TEXT_REVISION)
    prototypes.add_argument("--prompt-template", default="a person will {action}")
    prototypes.add_argument("--batch-size", type=int, default=32)
    prototypes.add_argument("--device", default="auto")
    prototypes.set_defaults(handler=_prototype_command)

    prototype_audit = subparsers.add_parser(
        "prototype-audit", help="report text-prototype collisions on final usable train classes"
    )
    prototype_audit.add_argument("--label-mapping", type=Path, required=True)
    prototype_audit.add_argument("--prototypes", type=Path, required=True)
    prototype_audit.add_argument("--train-annotations", type=Path, required=True)
    prototype_audit.add_argument("--train-usable-manifest", type=Path, required=True)
    prototype_audit.add_argument("--output", type=Path, required=True)
    prototype_audit.set_defaults(handler=_prototype_audit_command)

    mapping = subparsers.add_parser(
        "label-mapping", help="raw-count candidate pruning; this is not the final vocabulary"
    )
    mapping.add_argument("--train-annotations", type=Path, required=True)
    mapping.add_argument("--output", type=Path, required=True)
    mapping.add_argument("--min-count", type=int, default=10)
    mapping.set_defaults(handler=_label_mapping_command)

    selection = subparsers.add_parser(
        "select-takes",
        help="select train/val take UIDs with usable causal body pose before video download",
    )
    selection.add_argument(
        "--data-root",
        type=Path,
        default=data_root_default,
        required=data_root_default is None,
    )
    selection.add_argument("--label-mapping", type=Path, required=True)
    selection.add_argument("--output-dir", type=Path, default=artifacts_dir)
    selection.add_argument(
        "--splits", nargs="+", choices=("train", "val"), default=("train", "val")
    )
    selection.add_argument("--horizons", type=float, nargs="+", default=(0.5, 1.0, 2.0, 4.0))
    selection.add_argument("--source-pose-fps", type=float, default=30.0)
    selection.add_argument("--min-count", type=int, default=10)
    selection.add_argument("--min-observation-frame-coverage", type=float, default=0.75)
    selection.add_argument("--min-observation-joint-coverage", type=float, default=0.5)
    selection.add_argument("--pose-filter-mode", choices=("legacy", "part-aware"), default="legacy")
    selection.add_argument("--part-threshold", action="append", default=[])
    selection.set_defaults(handler=_select_takes_command)

    final_mapping = subparsers.add_parser(
        "final-mapping", help="build the final train vocabulary after exact RGB+pose preflight"
    )
    final_mapping.add_argument(
        "--data-root",
        type=Path,
        default=data_root_default,
        required=data_root_default is None,
    )
    final_mapping.add_argument("--takes", type=Path, required=True)
    final_mapping.add_argument("--candidate-label-mapping", type=Path, required=True)
    final_mapping.add_argument("--train-annotations", type=Path, required=True)
    final_mapping.add_argument("--train-body-pose-dir", type=Path, required=True)
    final_mapping.add_argument("--train-camera-pose-dir", type=Path, required=True)
    final_mapping.add_argument("--output", type=Path, required=True)
    final_mapping.add_argument("--train-usable-manifest-output", type=Path)
    final_mapping.add_argument("--min-count", type=int, default=10)
    final_mapping.add_argument("--source-pose-fps", type=float, default=30.0)
    final_mapping.add_argument("--min-observation-frame-coverage", type=float, default=0.75)
    final_mapping.add_argument("--min-observation-joint-coverage", type=float, default=0.5)
    final_mapping.add_argument(
        "--pose-filter-mode", choices=("legacy", "part-aware"), default="legacy"
    )
    final_mapping.add_argument("--part-threshold", action="append", default=[])
    final_mapping.set_defaults(handler=_final_mapping_command)

    validation_manifest = subparsers.add_parser(
        "validation-manifest",
        help="freeze validation annotations under the final train preflight contract",
    )
    validation_manifest.add_argument(
        "--data-root",
        type=Path,
        default=data_root_default,
        required=data_root_default is None,
    )
    validation_manifest.add_argument("--takes", type=Path, required=True)
    validation_manifest.add_argument("--label-mapping", type=Path, required=True)
    validation_manifest.add_argument("--val-annotations", type=Path, required=True)
    validation_manifest.add_argument("--val-body-pose-dir", type=Path, required=True)
    validation_manifest.add_argument("--val-camera-pose-dir", type=Path, required=True)
    validation_manifest.add_argument("--output", type=Path, required=True)
    validation_manifest.set_defaults(handler=_validation_manifest_command)

    targets = subparsers.add_parser(
        "interaction-targets", help="generate confidence-weighted offline object targets"
    )
    targets.add_argument(
        "--data-root",
        type=Path,
        default=data_root_default,
        required=data_root_default is None,
    )
    targets.add_argument("--takes", type=Path, required=True)
    targets.add_argument("--annotations", type=Path, required=True)
    targets.add_argument("--label-mapping", type=Path, required=True)
    targets.add_argument("--usable-manifest", type=Path, required=True)
    targets.add_argument("--split", choices=("train", "val"), required=True)
    targets.add_argument("--object-prompts", type=Path, required=True)
    targets.add_argument("--output", type=Path, required=True)
    targets.add_argument("--preview-dir", type=Path)
    targets.add_argument("--model", default=DETECTOR_MODEL)
    targets.add_argument("--revision", default=DETECTOR_REVISION)
    targets.add_argument("--device", default="auto")
    targets.add_argument("--box-threshold", type=float, default=0.15)
    targets.add_argument("--text-threshold", type=float, default=0.2)
    targets.add_argument("--min-confidence", type=float, default=0.35)
    targets.add_argument("--min-stability-iou", type=float, default=0.5)
    targets.add_argument("--resize-scale", type=float, default=0.9)
    targets.add_argument("--brightness-scale", type=float, default=0.85)
    targets.add_argument("--max-samples", type=int)
    targets.add_argument("--save-every", type=int, default=50)
    targets.add_argument("--resume", action="store_true")
    targets.set_defaults(handler=_target_command)

    overlay = subparsers.add_parser(
        "spatial-overlay-audit",
        help="write deterministic real exo RGB + body-pose overlays for manual review",
    )
    overlay.add_argument(
        "--data-root",
        type=Path,
        default=data_root_default,
        required=data_root_default is None,
    )
    overlay.add_argument("--takes", type=Path, required=True)
    overlay.add_argument("--split", choices=("train", "val"), required=True)
    overlay.add_argument("--output-dir", type=Path, required=True)
    overlay.add_argument("--max-frames", type=int, default=50)
    overlay.add_argument("--source-pose-fps", type=float, default=30.0)
    overlay.add_argument("--seed", type=int, default=0)
    overlay.set_defaults(handler=_spatial_overlay_audit_command)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if getattr(args, "batch_size", 1) < 1 or getattr(args, "save_every", 1) < 1:
        raise ValueError("batch size and save interval must be positive")
    if (
        getattr(args, "min_count", 1) < 1
        or (
            getattr(args, "max_samples", None) is not None
            and args.max_samples < 1
        )
        or getattr(args, "max_frames", 1) < 1
    ):
        raise ValueError("count and sample limits must be positive")
    if any(
        not 0 <= value <= 1
        for value in (
            getattr(args, "min_observation_frame_coverage", 0.0),
            getattr(args, "min_observation_joint_coverage", 0.0),
        )
    ):
        raise ValueError("observation pose coverage thresholds must be in [0, 1]")
    if getattr(args, "source_pose_fps", 1.0) <= 0:
        raise ValueError("source pose fps must be positive")
    for name in ("box_threshold", "text_threshold", "min_confidence", "min_stability_iou"):
        value = getattr(args, name, None)
        if value is not None and not 0 <= value <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
    for name in ("resize_scale", "brightness_scale"):
        value = getattr(args, name, None)
        if value is not None and not 0 < value < 1:
            raise ValueError(f"{name} must be in (0, 1)")
    args.handler(args)


if __name__ == "__main__":
    main()
