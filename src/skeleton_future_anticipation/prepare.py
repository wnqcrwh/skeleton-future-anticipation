from __future__ import annotations

import argparse
import csv
import json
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
    build_action_text_prototypes,
    build_anticipation_windows,
    build_observation_timestamps,
    build_sample_manifest,
    detections_to_patch_targets,
    file_sha256,
    interaction_target_key,
    load_interaction_target_artifact,
    load_keystep_segments,
    load_label_descriptions,
    load_label_mapping,
    load_observation_pose,
    load_take_streams,
    observation_pose_coverage,
    read_video_frames,
    stable_text_detections,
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


def _label_mapping_command(args: argparse.Namespace) -> None:
    """Build a deterministic development mapping when benchmark files are unavailable."""

    counts: Counter[int] = Counter()
    names: defaultdict[int, Counter[str]] = defaultdict(Counter)
    scenarios: defaultdict[int, Counter[str]] = defaultdict(Counter)
    for annotation_path in args.annotations:
        for segment in load_keystep_segments(annotation_path, skip_invalid=True):
            counts[segment.step_unique_id] += 1
            names[segment.step_unique_id][segment.step_name] += 1
            scenarios[segment.step_unique_id][segment.scenario] += 1
    if len(counts) < args.num_classes:
        raise ValueError(
            f"only {len(counts)} distinct valid keysteps are available; "
            f"cannot build {args.num_classes} classes"
        )
    selected = sorted(counts, key=lambda step_id: (-counts[step_id], step_id))[
        : args.num_classes
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("label_id", "step_unique_id", "step_name", "scenario_name", "count"),
        )
        writer.writeheader()
        for label_id, step_id in enumerate(selected):
            writer.writerow(
                {
                    "label_id": label_id,
                    "step_unique_id": step_id,
                    "step_name": names[step_id].most_common(1)[0][0],
                    "scenario_name": scenarios[step_id].most_common(1)[0][0],
                    "count": counts[step_id],
                }
            )
    metadata_path = args.output.with_suffix(args.output.suffix + ".metadata.json")
    metadata_path.write_text(
        json.dumps(
            {
                "source": "derived_nonbenchmark_train_val_frequency",
                "selection_rule": "top frequency, then ascending step_unique_id",
                "num_classes": args.num_classes,
                "annotations": [
                    {"path": str(path), "sha256": file_sha256(path)}
                    for path in args.annotations
                ],
                "mapping_sha256": file_sha256(args.output),
                "minimum_selected_count": min(counts[step_id] for step_id in selected),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "classes": len(selected),
                "minimum_count": min(counts[step_id] for step_id in selected),
                "benchmark_comparable": False,
            }
        )
    )


def _select_takes_command(args: argparse.Namespace) -> None:
    """Select take UIDs whose causal skeleton input passes the training preflight."""

    config = SkeletonFutureConfig()
    mapping = load_label_mapping(args.label_mapping)
    streams = load_take_streams(args.data_root / "takes.json")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "mapping_sha256": file_sha256(args.label_mapping),
        "takes_sha256": file_sha256(args.data_root / "takes.json"),
        "horizons": [float(value) for value in args.horizons],
        "observation_frames": config.observation_frames,
        "model_fps": float(config.fps),
        "source_pose_fps": float(args.source_pose_fps),
        "min_observation_frame_coverage": float(args.min_observation_frame_coverage),
        "min_observation_joint_coverage": float(args.min_observation_joint_coverage),
        "splits": {},
    }

    for split in args.splits:
        annotations = args.data_root / f"annotations/keystep_{split}.json"
        body_pose_dir = args.data_root / f"annotations/ego_pose/{split}/body/annotation"
        camera_pose_dir = args.data_root / f"annotations/ego_pose/{split}/camera_pose"
        segments = load_keystep_segments(
            annotations, label_mapping=mapping, skip_invalid=True
        )
        windows = build_anticipation_windows(
            segments,
            observation_seconds=config.observation_frames / config.fps,
            horizons=tuple(args.horizons),
        )
        samples = build_sample_manifest(
            windows,
            streams,
            data_root=args.data_root,
            body_pose_dir=body_pose_dir,
            camera_pose_dir=camera_pose_dir,
            require_pose=True,
        )
        candidate_takes = {sample.window.segment.take_uid for sample in samples}
        selected_takes: set[str] = set()
        for sample in samples:
            take_uid = sample.window.segment.take_uid
            if take_uid in selected_takes:
                continue
            try:
                pose = load_observation_pose(
                    sample,
                    num_frames=config.observation_frames,
                    model_fps=config.fps,
                    source_pose_fps=args.source_pose_fps,
                )
                frame_coverage, joint_coverage = observation_pose_coverage(pose)
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                continue
            if (
                frame_coverage >= args.min_observation_frame_coverage
                and joint_coverage >= args.min_observation_joint_coverage
            ):
                selected_takes.add(take_uid)

        selected = sorted(selected_takes)
        if not selected:
            raise ValueError(f"no {split} take passes the observation-pose preflight")
        output = args.output_dir / f"{split}_take_uids.txt"
        output.write_text("\n".join(selected) + "\n", encoding="utf-8")
        report["splits"][split] = {
            "annotations_sha256": file_sha256(annotations),
            "mapped_segments": len(segments),
            "candidate_windows": len(windows),
            "takes_with_pose_files": len(candidate_takes),
            "selected_takes": len(selected),
            "output": str(output),
        }

    metadata = args.output_dir / "take_selection.json"
    metadata.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"metadata": str(metadata), **report["splits"]}, ensure_ascii=False))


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
    prompts = _load_prompts(args.object_prompts)
    segments = load_keystep_segments(args.annotations, label_mapping=mapping, skip_invalid=True)
    windows = build_anticipation_windows(
        segments, observation_seconds=4.0, horizons=tuple(args.horizons)
    )
    samples = build_sample_manifest(
        windows,
        load_take_streams(args.takes),
        data_root=args.data_root,
        body_pose_dir=args.data_root,
        camera_pose_dir=args.data_root,
    )
    samples = [sample for sample in samples if sample.exo_video.is_file()]
    if args.max_samples is not None:
        samples = samples[: args.max_samples]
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
        "prompts_sha256": file_sha256(args.object_prompts),
        "annotations_sha256": file_sha256(args.annotations),
        "takes_sha256": file_sha256(args.takes),
        "observation_frames": 60,
        "model_fps": 15.0,
        "scout_frames": 4,
        "patch_size": 14,
        "horizons": [float(value) for value in args.horizons],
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
        observation_times = build_observation_timestamps(sample.window, num_frames=60, fps=15)
        indices = scout_frame_indices(60, 4)
        scout_times = torch.tensor(observation_times, dtype=torch.float64).index_select(0, indices)
        frames, valid = read_video_frames(sample.exo_video, scout_times.tolist())
        if not valid.all():
            raise ValueError(f"missing scout RGB frames for {sample_key}")
        sample_prompts = prompts.get(sample.label_id, ())
        if sample_prompts:
            detections = stable_text_detections(
                frames,
                sample_prompts,
                detector,
                resize_scale=args.resize_scale,
                brightness_scale=args.brightness_scale,
                min_stability_iou=args.min_stability_iou,
            )
        else:
            detections = tuple(torch.empty(0, 5) for _ in range(frames.shape[0]))
        target = detections_to_patch_targets(
            detections,
            image_size=frames.shape[-2:],
            grid_size=(frames.shape[-2] // 14, frames.shape[-1] // 14),
            min_confidence=args.min_confidence,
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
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

    mapping = subparsers.add_parser(
        "label-mapping",
        help="derive a deterministic development mapping (not benchmark-comparable)",
    )
    mapping.add_argument("--annotations", type=Path, nargs="+", required=True)
    mapping.add_argument("--output", type=Path, required=True)
    mapping.add_argument("--num-classes", type=int, default=278)
    mapping.set_defaults(handler=_label_mapping_command)

    selection = subparsers.add_parser(
        "select-takes",
        help="select train/val take UIDs with usable causal body pose before video download",
    )
    selection.add_argument("--data-root", type=Path, required=True)
    selection.add_argument("--label-mapping", type=Path, required=True)
    selection.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    selection.add_argument("--splits", nargs="+", choices=("train", "val"), default=("train", "val"))
    selection.add_argument("--horizons", type=float, nargs="+", default=(0.5, 1.0, 2.0, 4.0))
    selection.add_argument("--source-pose-fps", type=float, default=30.0)
    selection.add_argument("--min-observation-frame-coverage", type=float, default=0.75)
    selection.add_argument("--min-observation-joint-coverage", type=float, default=0.5)
    selection.set_defaults(handler=_select_takes_command)

    targets = subparsers.add_parser(
        "interaction-targets", help="generate confidence-weighted offline object targets"
    )
    targets.add_argument("--data-root", type=Path, required=True)
    targets.add_argument("--takes", type=Path, required=True)
    targets.add_argument("--annotations", type=Path, required=True)
    targets.add_argument("--label-mapping", type=Path, required=True)
    targets.add_argument("--object-prompts", type=Path, required=True)
    targets.add_argument("--output", type=Path, required=True)
    targets.add_argument("--preview-dir", type=Path)
    targets.add_argument("--model", default=DETECTOR_MODEL)
    targets.add_argument("--revision", default=DETECTOR_REVISION)
    targets.add_argument("--device", default="auto")
    targets.add_argument("--horizons", type=float, nargs="+", default=(0.5, 1.0, 2.0, 4.0))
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if getattr(args, "batch_size", 1) < 1 or getattr(args, "save_every", 1) < 1:
        raise ValueError("batch size and save interval must be positive")
    if getattr(args, "num_classes", 1) < 1 or (
        getattr(args, "max_samples", None) is not None and args.max_samples < 1
    ):
        raise ValueError("class and sample limits must be positive")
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
