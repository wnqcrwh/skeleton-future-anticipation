from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from skeleton_future_anticipation.config import SkeletonFutureConfig
from skeleton_future_anticipation.ego_exo4d import (
    REQUIRED_HORIZONS,
    CorePreflightContract,
    EgoExo4DAnnotationSample,
    EgoExo4DAnticipationDataset,
    annotation_key,
    load_label_mapping,
    load_take_streams,
)
from skeleton_future_anticipation.training import _build_samples_from_manifest


@dataclass(frozen=True)
class ReviewCandidate:
    split: str
    annotation_key: str
    take_uid: str
    step_unique_id: int
    label_id: int
    step_name: str
    start_time: float
    end_time: float
    median_confidence: float
    identity_link: float
    jitter: float
    hand_coverage: float
    sample: EgoExo4DAnnotationSample


def select_review_candidates(
    candidates: list[ReviewCandidate],
    *,
    per_risk: int,
    random_count: int,
    seed: int,
) -> list[tuple[str, ReviewCandidate]]:
    """Select disjoint high-risk takes, then deterministic split/label-stratified controls."""

    if min(per_risk, random_count) < 0 or not candidates:
        raise ValueError("review counts must be non-negative and candidates non-empty")
    by_take: dict[str, ReviewCandidate] = {}
    for candidate in sorted(candidates, key=lambda item: item.annotation_key):
        if candidate.take_uid in by_take:
            raise ValueError("review candidates must contain at most one annotation per take")
        by_take[candidate.take_uid] = candidate

    selected: list[tuple[str, ReviewCandidate]] = []
    selected_takes: set[str] = set()
    rankings = (
        ("low_confidence", lambda item: item.median_confidence),
        ("low_identity_link", lambda item: item.identity_link),
        ("high_jitter", lambda item: -item.jitter),
        ("low_hand_coverage", lambda item: item.hand_coverage),
    )
    for category, key in rankings:
        available = sorted(candidates, key=lambda item: (key(item), item.annotation_key))
        for candidate in available:
            if candidate.take_uid in selected_takes:
                continue
            selected.append((category, candidate))
            selected_takes.add(candidate.take_uid)
            if sum(name == category for name, _ in selected) == per_risk:
                break

    rng = random.Random(seed)
    remaining = [item for item in candidates if item.take_uid not in selected_takes]
    split_targets = {
        "train": random_count - random_count // 3,
        "val": random_count // 3,
    }
    for split, target in split_targets.items():
        groups: defaultdict[int, list[ReviewCandidate]] = defaultdict(list)
        for candidate in remaining:
            if candidate.split == split:
                groups[candidate.label_id].append(candidate)
        for group in groups.values():
            rng.shuffle(group)
        labels = sorted(groups)
        rng.shuffle(labels)
        while labels and target:
            next_labels = []
            for label in labels:
                if not groups[label] or not target:
                    continue
                candidate = groups[label].pop()
                selected.append((f"random_{split}", candidate))
                selected_takes.add(candidate.take_uid)
                target -= 1
                if groups[label]:
                    next_labels.append(label)
            labels = next_labels

    target_total = 4 * per_risk + random_count
    remaining = [item for item in candidates if item.take_uid not in selected_takes]
    rng.shuffle(remaining)
    for candidate in remaining[: max(0, target_total - len(selected))]:
        selected.append(("random_fill", candidate))
    return selected


BODY_EDGES = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)
FOOT_EDGES = (
    (15, 17),
    (15, 18),
    (15, 19),
    (17, 18),
    (17, 19),
    (16, 20),
    (16, 21),
    (16, 22),
    (20, 21),
    (20, 22),
)
HAND_TEMPLATE = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)


def _hand_edges(offset: int, wrist: int) -> tuple[tuple[int, int], ...]:
    return ((wrist, offset),) + tuple(
        (left + offset, right + offset) for left, right in HAND_TEMPLATE
    )


def _draw_pose(frame: torch.Tensor, pose: torch.Tensor, cv2) -> np.ndarray:
    image = frame.mul(255).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    height, width = image.shape[:2]
    points = pose[:, :2].numpy().copy()
    points[:, 0] = (points[:, 0] + 1) * (width - 1) / 2
    points[:, 1] = (points[:, 1] + 1) * (height - 1) / 2
    confidence = pose[:, 2].numpy()
    valid = confidence >= 0.2

    def draw_edges(edges, color, thickness=2):
        for left, right in edges:
            if valid[left] and valid[right]:
                cv2.line(
                    image,
                    tuple(np.rint(points[left]).astype(int)),
                    tuple(np.rint(points[right]).astype(int)),
                    color,
                    thickness,
                    cv2.LINE_AA,
                )

    draw_edges(BODY_EDGES, (40, 220, 40), 3)
    draw_edges(FOOT_EDGES, (0, 170, 255), 2)
    draw_edges(_hand_edges(91, 9), (255, 220, 0), 2)
    draw_edges(_hand_edges(112, 10), (255, 0, 220), 2)
    colors = (
        (0, 23, (40, 220, 40)),
        (91, 112, (255, 220, 0)),
        (112, 133, (255, 0, 220)),
    )
    for start, end, color in colors:
        for index in range(start, end):
            if valid[index]:
                cv2.circle(
                    image,
                    tuple(np.rint(points[index]).astype(int)),
                    2 if index >= 23 else 3,
                    color,
                    -1,
                    cv2.LINE_AA,
                )
    return image


def _render_clip(
    output: Path,
    category: str,
    candidate: ReviewCandidate,
    item: dict[str, torch.Tensor],
) -> None:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("opencv-python-headless is required for QC rendering") from error
    videos = item["exo_video"]
    poses = item["tracked_pose"]
    if videos.shape[:2] != (4, 60) or poses.shape[:3] != (4, 60, 133):
        raise ValueError("manual QC expects four 60-frame WholeBody133 windows")
    panel_width, panel_height, banner_height = 480, 274, 52
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        15.0,
        (2 * panel_width, 2 * panel_height + banner_height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot create QC video: {output}")
    try:
        for frame_index in range(videos.shape[1]):
            canvas = np.zeros((2 * panel_height + banner_height, 2 * panel_width, 3), np.uint8)
            title = (
                f"{candidate.split} | {category} | {candidate.take_uid[:12]} | "
                f"step={candidate.step_unique_id} {candidate.step_name[:38]}"
            )
            cv2.putText(
                canvas,
                title,
                (12, 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            metrics = (
                f"conf={candidate.median_confidence:.3f}  link={candidate.identity_link:.3f}  "
                f"jitter={candidate.jitter:.3f}  hand={candidate.hand_coverage:.3f}"
            )
            cv2.putText(
                canvas,
                metrics,
                (12, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (190, 220, 255),
                1,
                cv2.LINE_AA,
            )
            for horizon_index, horizon in enumerate(REQUIRED_HORIZONS):
                panel = _draw_pose(
                    videos[horizon_index, frame_index], poses[horizon_index, frame_index], cv2
                )
                panel = cv2.resize(panel, (panel_width, panel_height), interpolation=cv2.INTER_AREA)
                cv2.putText(
                    panel,
                    f"horizon {horizon:g}s",
                    (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                row, column = divmod(horizon_index, 2)
                top = banner_height + row * panel_height
                left = column * panel_width
                canvas[top : top + panel_height, left : left + panel_width] = panel
            writer.write(canvas)
    finally:
        writer.release()


def _load_split_samples(
    *,
    split: str,
    manifest: Path,
    annotations: Path,
    mapping_path: Path,
    mapping: dict[int, int],
    takes: Path,
    data_root: Path,
    tracked_pose_dir: Path,
    contract: CorePreflightContract,
    expected_calibration_hash: str | None,
) -> list[EgoExo4DAnnotationSample]:
    return _build_samples_from_manifest(
        manifest,
        annotations,
        mapping_path,
        mapping,
        takes,
        load_take_streams(takes),
        split=split,
        contract=contract,
        data_root=data_root,
        tracked_pose_dir=tracked_pose_dir,
        limit=None,
        expected_calibration_manifest_sha256=expected_calibration_hash,
    )


def _load_quality_by_take(tracked_pose_dir: Path) -> dict[str, dict[str, object]]:
    result = {}
    for sidecar in sorted(tracked_pose_dir.glob("*.npz.json")):
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        take_uid = payload.get("take_uid")
        quality = payload.get("quality")
        expected_uid = sidecar.name.removesuffix(".npz.json")
        if take_uid != expected_uid or not isinstance(quality, dict):
            raise ValueError(f"invalid tracker sidecar: {sidecar}")
        result[take_uid] = quality
    if not result:
        raise ValueError(f"no tracker sidecars found in {tracked_pose_dir}")
    return result


def run(args: argparse.Namespace) -> dict[str, object]:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError(f"QC output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mapping = load_label_mapping(args.label_mapping)
    mapping_metadata = json.loads(
        args.label_mapping.with_suffix(args.label_mapping.suffix + ".metadata.json").read_text(
            encoding="utf-8"
        )
    )
    contract = CorePreflightContract.from_mapping(mapping_metadata["preflight_contract"])
    train_samples = _load_split_samples(
        split="train",
        manifest=args.train_manifest,
        annotations=args.train_annotations,
        mapping_path=args.label_mapping,
        mapping=mapping,
        takes=args.takes,
        data_root=args.data_root,
        tracked_pose_dir=args.tracked_pose_dir,
        contract=contract,
        expected_calibration_hash=mapping_metadata["calibration_manifest_sha256"],
    )
    val_samples = _load_split_samples(
        split="val",
        manifest=args.val_manifest,
        annotations=args.val_annotations,
        mapping_path=args.label_mapping,
        mapping=mapping,
        takes=args.takes,
        data_root=args.data_root,
        tracked_pose_dir=args.tracked_pose_dir,
        contract=contract,
        expected_calibration_hash=None,
    )
    quality_by_take = _load_quality_by_take(args.tracked_pose_dir)
    candidates: list[ReviewCandidate] = []
    for split, samples in (("train", train_samples), ("val", val_samples)):
        by_take: defaultdict[str, list[EgoExo4DAnnotationSample]] = defaultdict(list)
        for sample in samples:
            by_take[sample.group.segment.take_uid].append(sample)
        for take_uid, take_samples in sorted(by_take.items()):
            take_samples.sort(key=lambda item: annotation_key(item.group.segment))
            sample = take_samples[len(take_samples) // 2]
            segment = sample.group.segment
            quality = quality_by_take.get(take_uid)
            if quality is None:
                raise ValueError(f"tracker quality sidecar is missing for {take_uid}")
            candidates.append(
                ReviewCandidate(
                    split=split,
                    annotation_key=annotation_key(segment),
                    take_uid=take_uid,
                    step_unique_id=segment.step_unique_id,
                    label_id=segment.target_id,
                    step_name=segment.step_name,
                    start_time=segment.start_time,
                    end_time=segment.end_time,
                    median_confidence=float(quality["median_confidence"]),
                    identity_link=float(quality["identity_median_link_score"]),
                    jitter=float(quality["normalized_median_jitter"]),
                    hand_coverage=float(quality["active_hand_joint_coverage"]),
                    sample=sample,
                )
            )
    selected = select_review_candidates(
        candidates,
        per_risk=args.per_risk,
        random_count=args.random_count,
        seed=args.seed,
    )
    config = SkeletonFutureConfig(num_classes=len(mapping))
    rows = []
    for index, (category, candidate) in enumerate(selected, start=1):
        dataset = EgoExo4DAnticipationDataset(
            [candidate.sample],
            label_mapping=mapping,
            class_text_embeddings=torch.ones(len(mapping), 1),
            num_classes=len(mapping),
            observation_frames=contract.observation_frames,
            model_fps=contract.model_fps,
            source_pose_fps=contract.source_pose_fps,
            min_pose_confidence=config.min_pose_confidence,
            scout_frames=config.scout_frames,
        )
        item = dataset[0]
        clip_name = f"{index:03d}_{category}_{candidate.split}_{candidate.take_uid[:8]}.mp4"
        _render_clip(args.output_dir / clip_name, category, candidate, item)
        rows.append(
            {
                "order": index,
                "split": candidate.split,
                "category": category,
                "annotation_key": candidate.annotation_key,
                "take_uid": candidate.take_uid,
                "label_id": candidate.label_id,
                "step_unique_id": candidate.step_unique_id,
                "step_name": candidate.step_name,
                "start_time": f"{candidate.start_time:.6f}",
                "end_time": f"{candidate.end_time:.6f}",
                "median_confidence": f"{candidate.median_confidence:.6f}",
                "identity_link": f"{candidate.identity_link:.6f}",
                "normalized_jitter": f"{candidate.jitter:.6f}",
                "active_hand_coverage": f"{candidate.hand_coverage:.6f}",
                "clip": clip_name,
                "decision": "",
                "notes": "",
            }
        )
        print(f"[{index}/{len(selected)}] {clip_name}", flush=True)
    manifest = args.output_dir / "review_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    readme = args.output_dir / "README.md"
    readme.write_text(
        "# Manual WholeBody133 QC\n\n"
        "Review clips in numeric order. Each 4-second clip shows the four model horizons. "
        "Fill `decision` with `pass`, `fail`, or `uncertain` in `review_manifest.csv`.\n\n"
        "Hard fail: wrong person, persistent left/right swap, skeleton/RGB misalignment, "
        "identity switch, or sustained gross hand/body drift. Brief occlusion, motion blur, "
        "and isolated missing fingertips are not hard failures.\n",
        encoding="utf-8",
    )
    summary = {
        "clips": len(rows),
        "categories": dict(
            sorted(
                (name, sum(row["category"] == name for row in rows))
                for name in {row["category"] for row in rows}
            )
        ),
        "manifest": str(manifest),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a stratified WholeBody133 manual-QC pack.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--takes", type=Path, required=True)
    parser.add_argument("--label-mapping", type=Path, required=True)
    parser.add_argument("--train-annotations", type=Path, required=True)
    parser.add_argument("--val-annotations", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--tracked-pose-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-risk", type=int, default=8)
    parser.add_argument("--random-count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261129)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.expanduser().resolve())
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
