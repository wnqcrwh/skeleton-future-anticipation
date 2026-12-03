from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.ego_exo4d_probe.plan_future_pose_intervals import (
    _add_identity_anchors,
    _tracker_interval_times,
)
from experiments.ego_exo4d_probe.run_rtmw_tracker import (
    _apply_future_teacher_quality_contract,
    _load_interval_plan_metadata,
    _onnx_sha256,
    _upgrade_legacy_model_hashes,
    _validate_identity_anchor_intervals,
    parse_args,
)
from skeleton_future_anticipation.ego_exo4d import file_sha256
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


def test_frozen_anchor_constrains_future_track_to_the_same_person() -> None:
    frozen = _person(55, confidence=0.7)
    distractor = _person(110, confidence=0.99)
    frames = [
        _candidates(distractor, frozen),
        _candidates(_person(112, confidence=0.99), _person(57, confidence=0.7)),
    ]

    unanchored = select_primary_track((10, 11), frames, (100, 220))
    anchored = select_primary_track(
        (10, 11),
        frames,
        (100, 220),
        anchors={10: _candidates(frozen)},
        require_anchor_per_segment=True,
    )

    assert unanchored.bboxes[0].mean() > anchored.bboxes[0].mean()
    assert anchored.selected_indices.tolist() == [1, 1]


def test_frozen_anchor_fails_closed_when_no_candidate_matches() -> None:
    with pytest.raises(ValueError, match="frozen identity"):
        select_primary_track(
            (10,),
            [_candidates(_person(40), _person(80))],
            (100, 220),
            anchors={10: _candidates(_person(190))},
            require_anchor_per_segment=True,
        )


def test_future_interval_plan_adds_eight_recent_core_anchor_frames() -> None:
    anchored = _add_identity_anchors(
        [(20, 25), (40, 45)],
        set(range(12, 20)) | set(range(32, 40)),
        source_fps=15,
    )
    assert anchored == [[12, 25], [32, 45]]

    start, end = _tracker_interval_times(143, 166, 15)
    assert np.ceil(start * 15 - 1e-9) == 143
    assert np.floor(end * 15 + 1e-9) == 166


def test_identity_qc_is_enforced_for_each_interval() -> None:
    person = _person(60)
    frame_ids = list(range(10, 22))
    candidates = [_candidates(person) for _ in frame_ids]
    anchors = {frame: _candidates(person) for frame in range(10, 15)}
    track = select_primary_track(frame_ids, candidates, (100, 220))

    with pytest.raises(ValueError, match="identity anchor QC failed"):
        _validate_identity_anchor_intervals(
            [(10 / 15, 14 / 15, "train"), (17 / 15, 21 / 15, "train")],
            tracker_fps=15,
            frame_ids=frame_ids,
            candidates=candidates,
            track=track,
            anchors=anchors,
        )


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


def test_masked_future_teacher_does_not_reuse_causal_input_gap_limit() -> None:
    metadata = {
        "passed": False,
        "quality": {
            "reliable_body_frame_coverage": 0.5,
            "overall_joint_coverage": 0.92,
            "root_support_coverage": 0.92,
            "median_confidence": 0.93,
            "active_hand_joint_coverage": 0.92,
            "identity_median_link_score": 0.97,
            "max_missing_frame_gap": 10.0,
        },
        "identity_anchor_qc": {"passed": True},
    }

    assert _apply_future_teacher_quality_contract(metadata)
    assert metadata["generic_pose_passed"] is False
    assert metadata["future_teacher_passed"] is True
    assert metadata["quality_profile"] == "future_teacher_v1"
    assert metadata["passed"] is True
    assert (
        metadata["future_teacher_quality_contract"]["minimum_reliable_body_frame_coverage"] == 0.5
    )
    assert metadata["future_teacher_quality_contract"]["maximum_missing_frame_gap"] is None

    metadata["quality"]["reliable_body_frame_coverage"] = 0.49
    assert _apply_future_teacher_quality_contract(metadata)
    assert metadata["future_teacher_passed"] is False
    assert metadata["passed"] is False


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


def test_future_interval_metadata_is_bound_to_the_csv_hash(tmp_path: Path) -> None:
    intervals = tmp_path / "future.csv"
    intervals.write_text("split,interval_id,take_uid,start_time,end_time\n", encoding="utf-8")
    metadata = intervals.with_suffix(".csv.metadata.json")
    metadata.write_text(
        json.dumps(
            {
                "stage": "future_pose_interval_plan",
                "intervals_sha256": file_sha256(intervals),
            }
        ),
        encoding="utf-8",
    )
    assert _load_interval_plan_metadata(intervals)["stage"] == "future_pose_interval_plan"
    intervals.write_text("drift", encoding="utf-8")
    with pytest.raises(ValueError, match="metadata has drifted"):
        _load_interval_plan_metadata(intervals)
