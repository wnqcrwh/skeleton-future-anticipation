from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
import sys
import time
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np

from skeleton_future_anticipation.ego_exo4d import file_sha256, load_take_streams
from skeleton_future_anticipation.external_tracker import (
    PoseCandidates,
    boxes_from_keypoints,
    candidate_identity_metrics,
    select_primary_track,
    simcc_visibility_scores,
    write_track_artifact,
)

MIN_IDENTITY_ANCHOR_FRAMES = 5
MIN_IDENTITY_ANCHOR_IOU = 0.7
MAX_IDENTITY_ANCHOR_POSE_DISTANCE = 0.1

FUTURE_TEACHER_QUALITY_CONTRACT = {
    "minimum_reliable_body_frame_coverage": 0.5,
    "minimum_overall_joint_coverage": 0.5,
    "minimum_root_support_coverage": 0.5,
    "minimum_median_confidence": 0.3,
    "minimum_active_hand_joint_coverage": 0.1,
    "minimum_identity_median_link_score": 0.2,
    # Future labels are confidence-masked downstream, so a contiguous-gap limit from the
    # causal-input eligibility contract is not applicable here. Exact global target coverage
    # is checked separately by the training preflight.
    "maximum_missing_frame_gap": None,
}

RTMW_MODES = ("performance", "balanced")
RTMW_VISIBILITY = {
    "performance": {"sigma": (6.0, 6.93), "decode_beta": 150.0},
    "balanced": {"sigma": (4.9, 5.66), "decode_beta": 150.0},
}


def _onnx_sha256(component, name: str) -> str:
    path = Path(str(getattr(component, "onnx_model", "")))
    if not path.is_file():
        raise ValueError(f"RTMLib {name} did not expose a local ONNX weight file")
    return file_sha256(path)


def _upgrade_legacy_model_hashes(
    metadata: dict[str, object], provenance: dict[str, object]
) -> bool:
    expected_model = provenance.get("model")
    actual_model = metadata.get("model")
    if not isinstance(expected_model, dict) or not isinstance(actual_model, dict):
        return False
    hash_fields = {"detector_sha256", "pose_sha256"}
    if hash_fields & actual_model.keys():
        return False
    if {
        key: value for key, value in expected_model.items() if key not in hash_fields
    } != actual_model:
        return False
    if any(metadata.get(key) != value for key, value in provenance.items() if key != "model"):
        return False
    metadata["model"] = expected_model
    return True


def _apply_future_teacher_quality_contract(metadata: dict[str, object]) -> bool:
    """Apply the masked auxiliary-teacher gate without hiding generic-pose diagnostics."""

    quality = metadata.get("quality")
    identity = metadata.get("identity_anchor_qc")
    if not isinstance(quality, dict) or not isinstance(identity, dict):
        raise TypeError("future teacher metadata is missing quality or identity QC")
    required = {
        "reliable_body_frame_coverage": 0.5,
        "overall_joint_coverage": 0.5,
        "root_support_coverage": 0.5,
        "median_confidence": 0.3,
        "active_hand_joint_coverage": 0.1,
        "identity_median_link_score": 0.2,
    }
    values = {name: float(quality.get(name, math.nan)) for name in required}
    future_passed = bool(identity.get("passed")) and all(
        math.isfinite(values[name]) and values[name] >= threshold
        for name, threshold in required.items()
    )
    generic_passed = bool(metadata.get("generic_pose_passed", metadata.get("passed")))
    previous = (
        metadata.get("generic_pose_passed"),
        metadata.get("future_teacher_passed"),
        metadata.get("quality_profile"),
        metadata.get("future_teacher_quality_contract"),
        metadata.get("passed"),
    )
    metadata["generic_pose_passed"] = generic_passed
    metadata["future_teacher_passed"] = future_passed
    metadata["quality_profile"] = "future_teacher_v1"
    metadata["future_teacher_quality_contract"] = FUTURE_TEACHER_QUALITY_CONTRACT
    metadata["passed"] = future_passed
    return previous != (
        metadata["generic_pose_passed"],
        metadata["future_teacher_passed"],
        metadata["quality_profile"],
        metadata["future_teacher_quality_contract"],
        metadata["passed"],
    )


def load_intervals(path: Path) -> dict[str, list[tuple[float, float, str]]]:
    grouped: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"split", "interval_id", "take_uid", "start_time", "end_time"}
        if reader.fieldnames is None or not required <= set(reader.fieldnames):
            raise ValueError("tracker intervals have an invalid header")
        for row in reader:
            start = float(row["start_time"])
            end = float(row["end_time"])
            if not all(math.isfinite(value) for value in (start, end)) or not 0 <= start < end:
                raise ValueError(f"invalid tracker interval: {row}")
            grouped[row["take_uid"]].append((start, end, row["split"]))
    if not grouped:
        raise ValueError("tracker interval file is empty")
    for take_uid, intervals in grouped.items():
        ordered = sorted(intervals)
        if any(left[1] > right[0] + 1e-9 for left, right in pairwise(ordered)):
            raise ValueError(f"overlapping intervals must be merged before tracking: {take_uid}")
        grouped[take_uid] = ordered
    return dict(grouped)


def _load_interval_plan_metadata(path: Path) -> dict[str, object] | None:
    metadata_path = path.with_suffix(path.suffix + ".metadata.json")
    if not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("intervals_sha256") != file_sha256(path):
        raise ValueError("tracker interval plan metadata has drifted")
    return metadata


def _load_frozen_identity_anchors(
    path: Path,
    *,
    take_uid: str,
    tracked_frame_ids: set[int],
    tracker_fps: float,
    image_size: tuple[int, int],
    video_sha256: str,
    model_provenance: dict[str, object],
) -> tuple[dict[int, PoseCandidates], dict[str, object]]:
    sidecar = path.with_suffix(path.suffix + ".json")
    if not path.is_file() or not sidecar.is_file():
        raise ValueError(f"frozen identity anchor is missing: {path}")
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    if (
        metadata.get("artifact_sha256") != file_sha256(path)
        or metadata.get("take_uid") != take_uid
        or metadata.get("video_sha256") != video_sha256
        or metadata.get("model") != model_provenance
        or not math.isclose(
            float(metadata.get("source_fps", math.nan)),
            tracker_fps,
            rel_tol=0,
            abs_tol=1e-6,
        )
        or tuple(metadata.get("image_size", ())) != image_size
    ):
        raise ValueError(f"frozen identity anchor provenance differs: {path}")
    with np.load(path, allow_pickle=False) as artifact:
        required = {
            "frame_ids",
            "source_fps",
            "image_size",
            "keypoints",
            "scores",
            "bboxes",
            "bbox_scores",
        }
        if not required <= set(artifact.files):
            raise ValueError(f"frozen identity anchor fields are invalid: {path}")
        frame_ids = np.asarray(artifact["frame_ids"])
        source_fps = np.asarray(artifact["source_fps"])
        artifact_image_size = np.asarray(artifact["image_size"])
        keypoints = np.asarray(artifact["keypoints"])
        scores = np.asarray(artifact["scores"])
        bboxes = np.asarray(artifact["bboxes"])
        bbox_scores = np.asarray(artifact["bbox_scores"])
    if (
        frame_ids.ndim != 1
        or not np.issubdtype(frame_ids.dtype, np.integer)
        or frame_ids.size == 0
        or np.any(frame_ids < 0)
        or np.any(frame_ids[1:] <= frame_ids[:-1])
        or source_fps.shape != ()
        or not math.isclose(float(source_fps), tracker_fps, rel_tol=0, abs_tol=1e-6)
        or artifact_image_size.shape != (2,)
        or tuple(int(value) for value in artifact_image_size) != image_size
        or keypoints.shape != (frame_ids.size, 133, 2)
        or scores.shape != (frame_ids.size, 133)
        or bboxes.shape != (frame_ids.size, 4)
        or bbox_scores.shape != (frame_ids.size,)
        or not all(np.isfinite(value).all() for value in (keypoints, scores, bboxes, bbox_scores))
    ):
        raise ValueError(f"frozen identity anchor arrays are invalid: {path}")
    anchors: dict[int, PoseCandidates] = {}
    for row, raw_frame in enumerate(frame_ids):
        frame = int(raw_frame)
        if frame not in tracked_frame_ids:
            continue
        if (
            int((scores[row, :17] >= 0.2).sum()) < 3
            or bbox_scores[row] < 0.2
            or np.any(bboxes[row, 2:] <= bboxes[row, :2])
        ):
            continue
        anchors[frame] = PoseCandidates(
            keypoints[row : row + 1].astype(np.float32, copy=False),
            scores[row : row + 1].astype(np.float32, copy=False),
            bboxes[row : row + 1].astype(np.float32, copy=False),
            bbox_scores[row : row + 1].astype(np.float32, copy=False),
        )
    return anchors, metadata


def _validate_identity_anchor_intervals(
    intervals: list[tuple[float, float, str]],
    *,
    tracker_fps: float,
    frame_ids: list[int],
    candidates: list[PoseCandidates],
    track,
    anchors: dict[int, PoseCandidates],
) -> dict[str, object]:
    row_by_frame = {frame: row for row, frame in enumerate(frame_ids)}
    records: list[dict[str, object]] = []
    for start, end, split in intervals:
        first = math.ceil(start * tracker_fps - 1e-9)
        last = math.floor(end * tracker_fps + 1e-9)
        overlap = sorted(frame for frame in anchors if first <= frame <= last)
        ious: list[float] = []
        pose_distances: list[float] = []
        for frame in overlap:
            row = row_by_frame[frame]
            selected = int(track.selected_indices[row])
            if selected < 0:
                continue
            iou, pose_distance = candidate_identity_metrics(
                anchors[frame], 0, candidates[row], selected
            )
            if math.isfinite(pose_distance):
                ious.append(iou)
                pose_distances.append(pose_distance)
        median_iou = float(np.median(ious)) if ious else 0.0
        median_pose_distance = float(np.median(pose_distances)) if pose_distances else math.inf
        passed = (
            len(ious) >= MIN_IDENTITY_ANCHOR_FRAMES
            and median_iou >= MIN_IDENTITY_ANCHOR_IOU
            and median_pose_distance <= MAX_IDENTITY_ANCHOR_POSE_DISTANCE
        )
        record = {
            "split": split,
            "first_frame": first,
            "last_frame": last,
            "matched_anchor_frames": len(ious),
            "median_bbox_iou": median_iou,
            "median_normalized_pose_distance": median_pose_distance,
            "passed": passed,
        }
        records.append(record)
        if not passed:
            raise ValueError(f"future track identity anchor QC failed: {record}")
    return {
        "minimum_anchor_frames": MIN_IDENTITY_ANCHOR_FRAMES,
        "minimum_median_bbox_iou": MIN_IDENTITY_ANCHOR_IOU,
        "maximum_median_normalized_pose_distance": MAX_IDENTITY_ANCHOR_POSE_DISTANCE,
        "intervals": records,
        "passed": True,
    }


def _dependencies():
    try:
        import cv2
        import onnxruntime
        from rtmlib import Wholebody
    except ImportError as error:
        raise SystemExit(
            "Install the tracker extra first: python -m pip install -e '.[tracker]'"
        ) from error
    if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
        raise RuntimeError("onnxruntime-gpu does not expose CUDAExecutionProvider")
    return cv2, onnxruntime, Wholebody


def _use_official_visibility_scores(model, mode: str) -> None:
    """Replace RTMLib's raw SimCC peak logits with MMPose visibility scores."""

    original_postprocess = model.pose_model.postprocess
    parameters = RTMW_VISIBILITY[mode]

    def postprocess(outputs, center, scale, simcc_split_ratio: float = 2.0):
        keypoints, _raw_scores = original_postprocess(
            outputs, center, scale, simcc_split_ratio=simcc_split_ratio
        )
        scores = simcc_visibility_scores(
            np.asarray(outputs[0]),
            np.asarray(outputs[1]),
            sigma=parameters["sigma"],
            decode_beta=parameters["decode_beta"],
        )
        return keypoints, scores

    model.pose_model.postprocess = postprocess


def _frame_candidates(model, frame: np.ndarray, image_size: tuple[int, int]) -> PoseCandidates:
    keypoints, scores = model(frame)
    keypoints = np.asarray(keypoints, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if keypoints.size == 0:
        keypoints = np.zeros((0, 133, 2), dtype=np.float32)
        scores = np.zeros((0, 133), dtype=np.float32)
    if keypoints.ndim != 3 or keypoints.shape[1:] != (133, 2):
        raise ValueError(f"RTMW returned unexpected keypoints: {keypoints.shape}")
    if scores.shape != keypoints.shape[:2]:
        raise ValueError(f"RTMW returned unexpected scores: {scores.shape}")
    bboxes, bbox_scores = boxes_from_keypoints(keypoints, scores, image_size)
    usable = (bboxes[:, 2] > bboxes[:, 0]) & (bboxes[:, 3] > bboxes[:, 1])
    return PoseCandidates(keypoints[usable], scores[usable], bboxes[usable], bbox_scores[usable])


def infer_take(
    video: Path,
    intervals: list[tuple[float, float, str]],
    *,
    tracker_fps: float,
    model,
    cv2,
) -> tuple[list[int], list[PoseCandidates], tuple[int, int]]:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"cannot open video: {video}")
    native_fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not math.isfinite(native_fps) or native_fps <= 0 or min(width, height) < 2:
        capture.release()
        raise ValueError(f"video metadata is invalid: {video}")

    frame_ids: list[int] = []
    candidates: list[PoseCandidates] = []
    inference_started = time.perf_counter()
    try:
        for start, end, _split in intervals:
            first_tracker_id = math.ceil(start * tracker_fps - 1e-9)
            last_tracker_id = math.floor(end * tracker_fps + 1e-9)
            if last_tracker_id < first_tracker_id:
                continue
            native_index = max(0, math.floor(start * native_fps))
            capture.set(cv2.CAP_PROP_POS_FRAMES, native_index)
            tracker_id = first_tracker_id
            while tracker_id <= last_tracker_id:
                target_time = tracker_id / tracker_fps
                target_native = round(target_time * native_fps)
                while native_index <= target_native:
                    ok, frame = capture.read()
                    if not ok:
                        raise ValueError(f"video ended inside selected interval: {video}")
                    native_index += 1
                if frame_ids and tracker_id <= frame_ids[-1]:
                    raise ValueError("tracker frame IDs must remain strictly increasing")
                frame_ids.append(tracker_id)
                candidates.append(_frame_candidates(model, frame, (height, width)))
                if len(frame_ids) % 300 == 0:
                    elapsed = time.perf_counter() - inference_started
                    print(
                        f"  processed {len(frame_ids)} frames "
                        f"({len(frame_ids) / max(elapsed, 1e-6):.1f} FPS)",
                        flush=True,
                    )
                tracker_id += 1
    finally:
        capture.release()
    if not frame_ids:
        raise ValueError(f"no tracker frames were selected: {video}")
    return frame_ids, candidates, (height, width)


def run(args: argparse.Namespace) -> dict[str, object]:
    if not math.isfinite(args.tracker_fps) or args.tracker_fps <= 0:
        raise ValueError("tracker_fps must be finite and positive")
    cv2, onnxruntime, Wholebody = _dependencies()
    intervals = load_intervals(args.intervals)
    interval_plan_metadata = _load_interval_plan_metadata(args.intervals)
    is_future_teacher = bool(
        interval_plan_metadata is not None
        and interval_plan_metadata.get("stage") == "future_pose_interval_plan"
    )
    if is_future_teacher and args.anchor_pose_dir is None:
        raise ValueError("future-pose interval plans require --anchor-pose-dir")
    streams = load_take_streams(args.takes)
    missing_takes = sorted(set(intervals) - streams.keys())
    if missing_takes:
        raise ValueError(f"interval takes are absent from takes.json: {missing_takes[:5]}")
    take_uids = sorted(intervals)
    if args.limit_takes is not None:
        take_uids = take_uids[: args.limit_takes]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = Wholebody(
        mode=args.mode,
        backend="onnxruntime",
        device="cuda",
        to_openpose=False,
    )
    _use_official_visibility_scores(model, args.mode)
    model_spec = Wholebody.MODE[args.mode]
    model_provenance = {
        "detector": model_spec["det"],
        "detector_input_size": list(model_spec["det_input_size"]),
        "pose": model_spec["pose"],
        "pose_input_size": list(model_spec["pose_input_size"]),
        "detector_sha256": _onnx_sha256(model.det_model, "detector"),
        "pose_sha256": _onnx_sha256(model.pose_model, "pose estimator"),
        "keypoints": 133,
        "confidence_decoder": {
            "name": "mmpose_simcc_visibility",
            "sigma": list(RTMW_VISIBILITY[args.mode]["sigma"]),
            "decode_beta": RTMW_VISIBILITY[args.mode]["decode_beta"],
        },
    }
    runtime_provenance = {
        "model": model_provenance,
        "rtmlib_version": importlib.metadata.version("rtmlib"),
        "onnxruntime_version": onnxruntime.__version__,
        "execution_provider": "CUDAExecutionProvider",
        "interval_plan_metadata_sha256": (
            file_sha256(args.intervals.with_suffix(args.intervals.suffix + ".metadata.json"))
            if interval_plan_metadata is not None
            else None
        ),
    }

    started = time.perf_counter()
    records = []
    for position, take_uid in enumerate(take_uids, start=1):
        stream = streams[take_uid]
        video = (
            stream.exo_video
            if stream.exo_video.is_absolute()
            else args.data_root / stream.exo_video
        )
        video_sha256 = file_sha256(video)
        anchor_path = (
            args.anchor_pose_dir / f"{take_uid}.npz" if args.anchor_pose_dir is not None else None
        )
        anchor_sha256 = None
        if anchor_path is not None:
            if not anchor_path.is_file():
                raise ValueError(f"frozen identity anchor is missing: {anchor_path}")
            anchor_sha256 = file_sha256(anchor_path)
        provenance = {
            "take_uid": take_uid,
            "track_key": f"rtmw:{take_uid}",
            "video_path": str(video.relative_to(args.data_root)),
            "video_sha256": video_sha256,
            "intervals_sha256": file_sha256(args.intervals),
            "identity_anchor_artifact_sha256": anchor_sha256,
            "identity_anchor_contract": (
                {
                    "minimum_anchor_frames": MIN_IDENTITY_ANCHOR_FRAMES,
                    "minimum_median_bbox_iou": MIN_IDENTITY_ANCHOR_IOU,
                    "maximum_median_normalized_pose_distance": (MAX_IDENTITY_ANCHOR_POSE_DISTANCE),
                }
                if anchor_path is not None
                else None
            ),
            **runtime_provenance,
        }
        destination = args.output_dir / f"{take_uid}.npz"
        sidecar = destination.with_suffix(destination.suffix + ".json")
        if destination.is_file() and sidecar.is_file() and not args.overwrite:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            if metadata.get("artifact_sha256") != file_sha256(destination):
                raise ValueError(f"existing tracker artifact has drifted: {destination}")
            metadata_changed = _upgrade_legacy_model_hashes(metadata, provenance)
            if is_future_teacher:
                metadata_changed |= _apply_future_teacher_quality_contract(metadata)
            if metadata_changed:
                sidecar.write_text(
                    json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
            if any(metadata.get(key) != value for key, value in provenance.items()):
                raise ValueError(
                    f"existing tracker provenance is stale; rerun with --overwrite: {destination}"
                )
            if metadata.get("passed") is not True:
                raise ValueError(f"existing tracker artifact failed quality QC: {destination}")
            if anchor_path is not None and not bool(
                metadata.get("identity_anchor_qc", {}).get("passed")
            ):
                raise ValueError(f"existing tracker identity QC is absent: {destination}")
            records.append({"take_uid": take_uid, **metadata})
            print(f"[{position}/{len(take_uids)}] verified existing {take_uid}", flush=True)
            continue
        frame_ids, candidates, image_size = infer_take(
            video,
            intervals[take_uid],
            tracker_fps=args.tracker_fps,
            model=model,
            cv2=cv2,
        )
        anchors: dict[int, PoseCandidates] = {}
        if anchor_path is not None:
            anchors, _anchor_metadata = _load_frozen_identity_anchors(
                anchor_path,
                take_uid=take_uid,
                tracked_frame_ids=set(frame_ids),
                tracker_fps=args.tracker_fps,
                image_size=image_size,
                video_sha256=video_sha256,
                model_provenance=model_provenance,
            )
        track = select_primary_track(
            frame_ids,
            candidates,
            image_size,
            anchors=anchors,
            min_anchor_similarity=MIN_IDENTITY_ANCHOR_IOU,
            require_anchor_per_segment=anchor_path is not None,
        )
        identity_anchor_qc = (
            _validate_identity_anchor_intervals(
                intervals[take_uid],
                tracker_fps=args.tracker_fps,
                frame_ids=frame_ids,
                candidates=candidates,
                track=track,
                anchors=anchors,
            )
            if anchor_path is not None
            else None
        )
        metadata = write_track_artifact(
            destination,
            frame_ids=frame_ids,
            source_fps=args.tracker_fps,
            image_size=image_size,
            track=track,
            provenance={**provenance, "identity_anchor_qc": identity_anchor_qc},
        )
        if is_future_teacher and _apply_future_teacher_quality_contract(metadata):
            sidecar.write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        if metadata.get("passed") is not True:
            raise ValueError(f"tracker artifact failed quality QC: {destination}")
        records.append({"take_uid": take_uid, **metadata})
        print(
            f"[{position}/{len(take_uids)}] {take_uid}: {len(frame_ids)} frames, "
            f"pass={metadata['passed']}",
            flush=True,
        )

    summary = {
        "format_version": 1,
        "intervals_sha256": file_sha256(args.intervals),
        "mode": args.mode,
        "tracker_fps": args.tracker_fps,
        "takes": len(records),
        "passed_takes": sum(bool(record["passed"]) for record in records),
        "seconds": time.perf_counter() - started,
        "records": records,
    }
    summary_output = args.summary_output or (args.output_dir / "tracker_summary.json")
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run RTMW WholeBody133 on an explicit immutable interval plan."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--takes", type=Path, required=True)
    parser.add_argument("--intervals", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--anchor-pose-dir", type=Path)
    parser.add_argument("--summary-output", type=Path)
    parser.add_argument("--mode", choices=RTMW_MODES, default="performance")
    parser.add_argument("--tracker-fps", type=float, default=15.0)
    parser.add_argument("--limit-takes", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    for name in ("data_root", "takes", "intervals", "output_dir"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.anchor_pose_dir is not None:
        args.anchor_pose_dir = args.anchor_pose_dir.expanduser().resolve()
    if args.summary_output is not None:
        args.summary_output = args.summary_output.expanduser().resolve()
    run(args)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
