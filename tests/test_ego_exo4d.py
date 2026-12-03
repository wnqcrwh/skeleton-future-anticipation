from __future__ import annotations

import sys
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from skeleton_future_anticipation.ego_exo4d import (
    REQUIRED_HORIZONS,
    AnticipationWindow,
    CorePreflightContract,
    EgoExo4DAnticipationDataset,
    KeystepSegment,
    TakeStreams,
    annotation_key,
    boxes_to_patch_confidence,
    boxes_to_patch_mask,
    build_annotation_groups,
    build_annotation_sample_manifest,
    build_anticipation_windows,
    build_future_pose_timestamps,
    build_observation_timestamps,
    build_sample_manifest,
    detections_to_patch_targets,
    load_label_mapping,
    merge_timestamp_groups,
    probe_video_frames,
    summarize_future_pose_coverage,
    timestamp_to_frame,
)
from skeleton_future_anticipation.parts import WHOLEBODY133_ROUTING_JOINTS


def segment(*, start: float = 10, step_id: int = 7, label_id: int = 0) -> KeystepSegment:
    return KeystepSegment(
        take_uid="take",
        take_name="take",
        scenario="assembly",
        start_time=start,
        end_time=start + 2,
        step_unique_id=step_id,
        label_id=label_id,
        step_name="pick object",
    )


def contract() -> CorePreflightContract:
    return CorePreflightContract(
        required_horizons=REQUIRED_HORIZONS,
        observation_frames=60,
        model_fps=15,
        source_pose_fps=15,
        min_observation_frame_coverage=0.75,
        min_observation_joint_coverage=0.5,
        min_root_coverage=0.5,
        min_median_confidence=0.3,
        min_active_hand_coverage=0.1,
        max_missing_frame_gap=6,
        min_usable_annotation_count=30,
    )


def test_preflight_contract_roundtrip_freezes_wholebody_quality_rules() -> None:
    value = contract()
    assert CorePreflightContract.from_mapping(value.to_dict()) == value
    assert set(value.to_dict()) == {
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


def test_windows_are_strictly_causal_and_have_no_future_fields() -> None:
    windows = build_anticipation_windows(
        [segment()], observation_seconds=4, horizons=REQUIRED_HORIZONS
    )
    assert [window.horizon for window in windows] == list(REQUIRED_HORIZONS)
    assert all(window.observation_end == 10 - window.horizon for window in windows)
    assert all(window.observation_start == window.observation_end - 4 for window in windows)
    assert set(AnticipationWindow.__dataclass_fields__) == {
        "segment",
        "horizon",
        "observation_start",
        "observation_end",
    }


def test_window_builder_drops_negative_history_and_rejects_bad_horizons() -> None:
    assert not build_anticipation_windows(
        [segment(start=3)], observation_seconds=4, horizons=(0.5,)
    )
    with pytest.raises(ValueError, match="positive"):
        build_anticipation_windows([segment()], observation_seconds=4, horizons=(0,))


def test_annotation_groups_require_all_four_horizons() -> None:
    windows = build_anticipation_windows(
        [segment()], observation_seconds=4, horizons=REQUIRED_HORIZONS
    )
    assert len(build_annotation_groups(windows)) == 1
    assert not build_annotation_groups(windows[:-1])


def test_observation_timestamps_end_before_the_action_horizon() -> None:
    window = build_anticipation_windows([segment()], observation_seconds=4, horizons=(0.5,))[0]
    timestamps = build_observation_timestamps(window, num_frames=60, fps=15)
    assert len(timestamps) == 60
    assert timestamps[-1] < window.observation_end
    assert timestamps[0] >= window.observation_start


def test_future_pose_timestamps_keep_one_fixed_axis_for_short_actions() -> None:
    full = build_future_pose_timestamps(10, 12)
    short = build_future_pose_timestamps(10, 10.25)

    assert len(full) == 15
    assert full[0] == 9.5
    assert full[-1] == 11
    assert short[0] == 9.5
    assert short[-1] == 11
    assert short == full
    assert all(left < right for left, right in pairwise(full))


def test_timestamp_groups_deduplicate_shared_horizon_frames() -> None:
    merged, indices = merge_timestamp_groups(((1.0, 2.0), (2.0, 3.0)))
    assert merged == (1.0, 2.0, 3.0)
    assert [value.tolist() for value in indices] == [[0, 1], [1, 2]]


def test_probe_video_frames_does_not_materialize_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")

    class Frame:
        height = 448
        width = 796
        pts = None

        def __init__(self, time: float) -> None:
            self.time = time

        def to_ndarray(self, **_kwargs):
            raise AssertionError("the lightweight probe must not convert pixels")

    class Container:
        streams = SimpleNamespace(video=[SimpleNamespace(average_rate=15, time_base=1 / 15)])

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def seek(self, *_args, **_kwargs) -> None:
            return None

        def decode(self, _stream):
            return iter((Frame(0.0), Frame(1 / 15), Frame(2 / 15)))

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=lambda _path: Container()))

    image_size, valid = probe_video_frames(video, (0.0, 1 / 15))

    assert image_size == (448, 796)
    assert valid.tolist() == [True, True]


def test_sample_manifest_materializes_only_exo_inputs(tmp_path: Path) -> None:
    stream = TakeStreams(
        take_uid="take",
        take_name="take",
        best_exo_camera="cam01",
        ego_camera="aria01",
        exo_video=Path("takes/take/exo.mp4"),
        ego_video=Path("takes/take/ego.mp4"),
        exo_calibration=Path("takes/take/gopro_calibs.csv"),
    )
    windows = build_anticipation_windows(
        [segment()], observation_seconds=4, horizons=REQUIRED_HORIZONS
    )
    groups = build_annotation_groups(windows)
    samples = build_annotation_sample_manifest(groups, {"take": stream}, data_root=tmp_path)

    assert len(samples) == 1
    sample = samples[0].horizons[0]
    assert sample.exo_video == tmp_path / stream.exo_video
    assert sample.exo_calibration == tmp_path / stream.exo_calibration
    assert sample.tracked_pose is None
    assert set(sample.__dataclass_fields__) == {
        "window",
        "label_id",
        "exo_video",
        "exo_camera",
        "exo_calibration",
        "tracked_pose",
        "pose_track_key",
        "tracked_pose_sha256",
    }


def test_single_window_manifest_remains_available_for_diagnostics(tmp_path: Path) -> None:
    stream = TakeStreams("take", "take", "cam01", "aria01", Path("exo.mp4"), Path("ego.mp4"))
    windows = build_anticipation_windows([segment()], observation_seconds=4, horizons=(0.5,))
    samples = build_sample_manifest(windows, {"take": stream}, data_root=tmp_path)
    assert len(samples) == 1
    assert samples[0].exo_video == tmp_path / "exo.mp4"


def test_annotation_key_is_stable_and_time_specific() -> None:
    assert annotation_key(segment()) == "take|7|10.000000|12.000000"
    assert annotation_key(segment(start=11)) != annotation_key(segment())


def test_timestamp_rounding_is_half_up() -> None:
    assert timestamp_to_frame(0.5 / 30, 30) == 1
    assert timestamp_to_frame(1.49 / 30, 30) == 1


def test_label_mapping_requires_contiguous_labels(tmp_path: Path) -> None:
    path = tmp_path / "mapping.csv"
    path.write_text("label_id,step_unique_id\n0,7\n1,9\n", encoding="utf-8")
    assert load_label_mapping(path) == {7: 0, 9: 1}
    path.write_text("label_id,step_unique_id\n0,7\n2,9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="contiguous"):
        load_label_mapping(path)


def test_patch_targets_preserve_confidence_and_validity() -> None:
    boxes = torch.tensor([[0.0, 0.0, 16.0, 16.0, 0.8]])
    mask = boxes_to_patch_mask(boxes[:, :4], image_size=(32, 32), grid_size=(2, 2))
    confidence = boxes_to_patch_confidence(
        boxes[:, :4], boxes[:, 4], image_size=(32, 32), grid_size=(2, 2)
    )
    assert mask.shape == (2, 2)
    assert mask[0, 0] == 1
    assert confidence[0, 0] == pytest.approx(0.8)

    target = detections_to_patch_targets(
        [boxes, torch.zeros(0, 5)], image_size=(32, 32), grid_size=(2, 2)
    )
    assert target["valid"].tolist() == [True, False]
    assert target["mask"][0, 0, 0] == pytest.approx(0.8)
    assert target["confidence"][0] == pytest.approx(0.8)
    assert target["confidence"][1] == 0


def test_contract_rejects_invalid_hand_and_gap_thresholds() -> None:
    payload = contract().to_dict()
    payload["min_active_hand_coverage"] = 1.1
    with pytest.raises(ValueError, match=r"\[0,1\]"):
        CorePreflightContract.from_mapping(payload)
    payload = contract().to_dict()
    payload["max_missing_frame_gap"] = -1
    with pytest.raises(ValueError, match="non-negative"):
        CorePreflightContract.from_mapping(payload)


def test_grouped_dataset_decodes_rgb_and_pose_once_per_annotation(tmp_path: Path) -> None:
    windows = build_anticipation_windows(
        [segment()], observation_seconds=2, horizons=REQUIRED_HORIZONS
    )
    group = build_annotation_groups(windows)[0]
    pose_path = tmp_path / "take.npz"
    frame_ids = np.arange(11, dtype=np.int64)
    keypoints = np.ones((11, 133, 2), dtype=np.float32)
    np.savez_compressed(
        pose_path,
        format_version=np.asarray(2, dtype=np.int64),
        frame_ids=frame_ids,
        source_fps=np.asarray(1.0),
        image_size=np.asarray((4, 4)),
        keypoints=keypoints,
        scores=np.ones((11, 133), dtype=np.float32),
        bboxes=np.ones((11, 4), dtype=np.float32),
        bbox_scores=np.ones(11, dtype=np.float32),
        link_scores=np.ones(11, dtype=np.float32),
    )
    stream = TakeStreams(
        "take", "take", "cam01", "aria01", tmp_path / "video.mp4", tmp_path / "ego.mp4"
    )
    item = build_annotation_sample_manifest([group], {"take": stream}, data_root=tmp_path)[0]
    item = replace(
        item,
        horizons=tuple(replace(sample, tracked_pose=pose_path) for sample in item.horizons),
    )
    calls = []

    def video_reader(_path, timestamps):
        calls.append(tuple(timestamps))
        return torch.ones(len(timestamps), 3, 4, 4), torch.ones(len(timestamps), dtype=torch.bool)

    dataset = EgoExo4DAnticipationDataset(
        [item],
        label_mapping={7: 0},
        class_text_embeddings=torch.ones(1, 2),
        num_classes=1,
        observation_frames=2,
        model_fps=1,
        source_pose_fps=1,
        interaction_patch_size=2,
        video_reader=video_reader,
    )

    value = dataset[0]

    assert len(calls) == 1
    assert value["exo_video"].shape == (4, 2, 3, 4, 4)
    assert value["tracked_pose"].shape == (4, 2, 133, 3)


def test_grouped_dataset_adds_shared_future_teacher_without_future_rgb(tmp_path: Path) -> None:
    short_action = replace(segment(), end_time=10.75)
    windows = build_anticipation_windows(
        [short_action], observation_seconds=2, horizons=REQUIRED_HORIZONS
    )
    group = build_annotation_groups(windows)[0]
    core_pose = tmp_path / "take.npz"
    future_dir = tmp_path / "future"
    future_dir.mkdir()

    def write_track(
        path: Path, frame_ids: np.ndarray, x: float, *, invalid_geometry: bool = False
    ) -> None:
        keypoints = np.full((len(frame_ids), 133, 2), (x, 2.0), dtype=np.float32)
        if invalid_geometry:
            keypoints[:, (5, 6), 0] = 0
            keypoints[:, (11, 12), 0] = 10
        np.savez_compressed(
            path,
            format_version=np.asarray(2, dtype=np.int64),
            frame_ids=frame_ids,
            source_fps=np.asarray(2.0),
            image_size=np.asarray((4, 4)),
            keypoints=keypoints,
            scores=np.ones((len(frame_ids), 133), dtype=np.float32),
            bboxes=np.tile(np.asarray((0, 0, 3, 3), dtype=np.float32), (len(frame_ids), 1)),
            bbox_scores=np.ones(len(frame_ids), dtype=np.float32),
            link_scores=np.ones(len(frame_ids), dtype=np.float32),
        )

    # The frozen causal artifact contains frames through 10.0s; frame 21 at
    # 10.5s is refilled, while frame 22 at 11.0s is correctly censored.
    write_track(core_pose, np.arange(21, dtype=np.int64), 1.0)
    write_track(future_dir / "take.npz", np.asarray((21,), dtype=np.int64), 2.0)
    stream = TakeStreams(
        "take", "take", "cam01", "aria01", tmp_path / "video.mp4", tmp_path / "ego.mp4"
    )
    item = build_annotation_sample_manifest([group], {"take": stream}, data_root=tmp_path)[0]
    item = replace(
        item,
        horizons=tuple(replace(sample, tracked_pose=core_pose) for sample in item.horizons),
    )
    decoded = []

    def video_reader(_path, timestamps):
        decoded.extend(timestamps)
        return torch.ones(len(timestamps), 3, 4, 4), torch.ones(len(timestamps), dtype=torch.bool)

    dataset = EgoExo4DAnticipationDataset(
        [item],
        label_mapping={7: 0},
        class_text_embeddings=torch.ones(1, 2),
        num_classes=1,
        future_pose_dir=future_dir,
        observation_frames=2,
        model_fps=1,
        source_pose_fps=2,
        interaction_patch_size=2,
        video_reader=video_reader,
    )

    value = dataset[0]

    assert max(decoded) < group.segment.start_time
    assert value["future_pose2d_target"].shape == (4, 15, 133, 2)
    assert value["future_pose2d_valid"].shape == (4, 15, 133)
    assert torch.equal(value["future_pose2d_target"][0], value["future_pose2d_target"][3])
    non_routing = torch.ones(133, dtype=torch.bool)
    non_routing[list(WHOLEBODY133_ROUTING_JOINTS)] = False
    assert not value["future_pose2d_valid"][..., non_routing].any()
    assert value["future_pose2d_valid"][0, 0, list(WHOLEBODY133_ROUTING_JOINTS)].all()
    assert not value["future_pose2d_valid"][:, -1].any()
    # Frozen core is preferred where exact; the refill is used only for absent exact frames.
    assert value["future_pose2d_target"][0, 0, 0, 0] < 0
    assert value["future_pose2d_target"][0, 7, 0, 0] > 0

    coverage = summarize_future_pose_coverage([item], future_pose_dir=future_dir, source_pose_fps=2)
    assert coverage["annotations"] == 1
    assert coverage["frame_coverage"] == 1
    assert coverage["routing_joint_coverage"] == 1

    write_track(
        future_dir / "take.npz",
        np.asarray((21,), dtype=np.int64),
        2.0,
        invalid_geometry=True,
    )
    geometry_masked_coverage = summarize_future_pose_coverage(
        [item], future_pose_dir=future_dir, source_pose_fps=2
    )
    assert geometry_masked_coverage["covered_bins"] < coverage["covered_bins"]
    assert (
        geometry_masked_coverage["covered_routing_joint_slots"]
        < coverage["covered_routing_joint_slots"]
    )

    empty_future_dir = tmp_path / "empty-future"
    empty_future_dir.mkdir()
    missing_teacher = EgoExo4DAnticipationDataset(
        [item],
        label_mapping={7: 0},
        class_text_embeddings=torch.ones(1, 2),
        num_classes=1,
        future_pose_dir=empty_future_dir,
        observation_frames=2,
        model_fps=1,
        source_pose_fps=2,
        interaction_patch_size=2,
        video_reader=video_reader,
    )[0]
    assert missing_teacher["future_pose2d_target"].shape == (4, 15, 133, 2)
    assert not missing_teacher["future_pose2d_valid"][0, 7].any()
    missing_coverage = summarize_future_pose_coverage(
        [item], future_pose_dir=empty_future_dir, source_pose_fps=2
    )
    assert 0 < missing_coverage["frame_coverage"] < 1
