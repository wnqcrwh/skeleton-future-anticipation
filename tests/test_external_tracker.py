from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.ego_exo4d_probe.run_rtmw_tracker import (
    _onnx_sha256,
    _upgrade_legacy_model_hashes,
    parse_args,
)
from skeleton_future_anticipation.external_pose import EXTERNAL_POSE_FORMAT_VERSION
from skeleton_future_anticipation.external_tracker import (
    PoseCandidates,
    boxes_from_keypoints,
    select_primary_track,
    simcc_visibility_scores,
    track_passes,
    track_quality,
    write_track_artifact,
)


def _person(center_x: float, confidence: float = 0.9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keypoints = np.zeros((133, 2), dtype=np.float32)
    keypoints[:, 0] = center_x
    keypoints[:, 1] = np.linspace(20, 80, 133)
    scores = np.full(133, confidence, dtype=np.float32)
    bbox = np.asarray((center_x - 20, 10, center_x + 20, 90), dtype=np.float32)
    return keypoints, scores, bbox


def _candidates(*people: tuple[np.ndarray, np.ndarray, np.ndarray]) -> PoseCandidates:
    return PoseCandidates(
        keypoints=np.stack([person[0] for person in people]),
        scores=np.stack([person[1] for person in people]),
        bboxes=np.stack([person[2] for person in people]),
        bbox_scores=np.asarray([0.9] * len(people), dtype=np.float32),
    )


def test_boxes_use_body_confidence_without_indexing_133_points_with_a_17_mask() -> None:
    keypoints, scores, _bbox = _person(60)
    boxes, confidence = boxes_from_keypoints(keypoints[None], scores[None], (100, 220))

    assert boxes.shape == (1, 4)
    assert boxes[0, 2] > boxes[0, 0]
    assert confidence[0] > 0.8


def test_simcc_visibility_scores_apply_axis_softmax_and_return_probabilities() -> None:
    simcc_x = np.zeros((1, 133, 2), dtype=np.float32)
    simcc_y = np.zeros((1, 133, 2), dtype=np.float32)
    simcc_x[:, :, 1] = np.log(3)

    scores = simcc_visibility_scores(simcc_x, simcc_y, sigma=(1.0, 1.0), decode_beta=1.0)

    assert scores.shape == (1, 133)
    assert np.allclose(scores, 0.625)
    assert np.all((0 <= scores) & (scores <= 1))


def test_primary_track_stays_with_one_identity_when_candidate_order_changes() -> None:
    left = _person(60)
    right = _person(150)
    frames = [
        _candidates(left, right),
        _candidates(right, _person(62)),
        _candidates(_person(64), right),
    ]

    track = select_primary_track((0, 1, 2), frames, (100, 220))

    centers = (track.bboxes[:, 0] + track.bboxes[:, 2]) / 2
    assert centers.max() - centers.min() < 10
    assert track.link_scores[1:].min() > 0.5


def test_missing_detection_is_preserved_and_fails_strict_coverage() -> None:
    empty = PoseCandidates(
        np.zeros((0, 133, 2), dtype=np.float32),
        np.zeros((0, 133), dtype=np.float32),
        np.zeros((0, 4), dtype=np.float32),
        np.zeros(0, dtype=np.float32),
    )
    frames = [_candidates(_person(60)), empty, empty, _candidates(_person(62))]
    track = select_primary_track((0, 1, 2, 3), frames, (100, 220))

    assert track.selected_indices.tolist() == [0, -1, -1, 0]
    assert track_quality(track)["detected_frame_fraction"] == 0.5
    assert not track_passes(track)


def test_artifact_and_sidecar_freeze_model_and_video_provenance(tmp_path: Path) -> None:
    frames = [_candidates(_person(60 + index)) for index in range(4)]
    track = select_primary_track((0, 1, 2, 3), frames, (100, 220))
    path = tmp_path / "take.npz"

    metadata = write_track_artifact(
        path,
        frame_ids=(0, 1, 2, 3),
        source_fps=15,
        image_size=(100, 220),
        track=track,
        provenance={
            "take_uid": "take",
            "track_key": "rtmw:take",
            "video_sha256": "a" * 64,
            "model": {"pose": "rtmw-l", "keypoints": 133},
        },
    )

    with np.load(path, allow_pickle=False) as artifact:
        assert int(artifact["format_version"]) == EXTERNAL_POSE_FORMAT_VERSION
        assert artifact["keypoints"].shape == (4, 133, 2)
        assert artifact["link_scores"].shape == (4,)
    sidecar = json.loads(path.with_suffix(".npz.json").read_text(encoding="utf-8"))
    assert sidecar == metadata
    assert metadata["track_key"] == "rtmw:take"
    assert metadata["model"]["keypoints"] == 133


def test_rtmw_model_hashes_are_frozen_and_legacy_sidecars_upgrade(tmp_path: Path) -> None:
    weight = tmp_path / "model.onnx"
    weight.write_bytes(b"weights")
    component = type("Component", (), {"onnx_model": str(weight)})()
    digest = _onnx_sha256(component, "pose")
    assert len(digest) == 64

    metadata = {"take_uid": "take", "model": {"pose": "official", "keypoints": 133}}
    provenance = {
        "take_uid": "take",
        "model": {
            "pose": "official",
            "keypoints": 133,
            "detector_sha256": "a" * 64,
            "pose_sha256": digest,
        },
    }
    assert _upgrade_legacy_model_hashes(metadata, provenance)
    assert metadata["model"] == provenance["model"]
    assert not _upgrade_legacy_model_hashes(metadata, provenance)


def test_rtmw_summary_can_be_written_outside_the_artifact_directory() -> None:
    args = parse_args(
        [
            "--data-root",
            "data",
            "--takes",
            "takes.json",
            "--intervals",
            "intervals.csv",
            "--output-dir",
            "wholebody133",
            "--summary-output",
            "refill/tracker_summary.json",
        ]
    )

    assert args.summary_output == Path("refill/tracker_summary.json")
