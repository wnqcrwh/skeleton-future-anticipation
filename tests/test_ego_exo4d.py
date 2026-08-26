import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, default_collate

from skeleton_future_anticipation.ego_exo4d import (
    CorePreflightContract,
    EgoExo4DAnticipationDataset,
    KeystepSegment,
    SampledPose,
    TakeStreams,
    audit_egopose_coverage,
    build_action_text_prototypes,
    build_annotation_groups,
    build_anticipation_windows,
    build_observation_timestamps,
    build_sample_manifest,
    build_teacher_timeline,
    calibration_manifest_sha256,
    detections_to_patch_targets,
    file_sha256,
    future_ego_teacher_canvas,
    generate_interaction_object_target,
    interaction_target_key,
    load_action_text_prototypes,
    load_egopose_2d,
    load_egopose_3d,
    load_interaction_target_artifact,
    load_keystep_segments,
    load_label_descriptions,
    load_label_mapping,
    load_observation_pose_coverage,
    load_take_streams,
    load_usable_annotation_manifest,
    observation_pose_passes,
    observation_pose_quality,
    resolve_annotation_ego_stream,
    stable_text_detections,
    timestamp_to_frame,
)
from skeleton_future_anticipation.spatial import DEFAULT_SPATIAL_FRAME_CONTRACT
from skeleton_future_anticipation.temporal import scout_frame_indices


def test_official_keystep_schema_builds_causal_windows() -> None:
    fixture = (
        Path(__file__).parents[1] / "experiments/ego_exo4d_probe/sample/keystep_segment_train.json"
    )
    segments = load_keystep_segments(fixture)
    windows = build_anticipation_windows(
        segments, observation_seconds=4.0, horizons=(0.5, 1.0, 2.0)
    )

    assert len(segments) == 3
    assert len(windows) == 5
    assert all(window.observation_end < window.segment.start_time for window in windows)
    timestamps = build_observation_timestamps(windows[0], num_frames=60, fps=15)
    assert timestamps[0] == pytest.approx(windows[0].observation_start)
    assert timestamps[-1] == pytest.approx(windows[0].observation_end - 1 / 15)
    assert all(window.teacher_start == window.segment.start_time - 1.0 for window in windows)
    assert all(window.teacher_search_start == window.segment.start_time - 0.5 for window in windows)
    assert all(window.teacher_end <= window.teacher_requested_end for window in windows)
    assert segments[1].target_id == 12


def test_explicit_label_mapping_overrides_source_label_id(tmp_path: Path) -> None:
    annotations = tmp_path / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "take_uid": "take",
                        "take_name": "take",
                        "scenario_name": "test",
                        "start_time": 5.0,
                        "end_time": 6.0,
                        "step_unique_id": 10,
                        "label_id": 35,
                        "step_name": "step",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    assert load_keystep_segments(annotations, label_mapping={10: 2})[0].label_id == 2


def test_usable_manifest_enforces_hashes_split_and_canonical_contract(tmp_path: Path) -> None:
    mapping = tmp_path / "mapping.csv"
    annotations = tmp_path / "annotations.json"
    takes = tmp_path / "takes.json"
    mapping.write_text("mapping", encoding="utf-8")
    annotations.write_text("annotations", encoding="utf-8")
    takes.write_text("takes", encoding="utf-8")
    contract = CorePreflightContract(
        required_horizons=(0.5, 1.0, 2.0, 4.0),
        observation_frames=60,
        model_fps=15,
        source_pose_fps=30,
        pose_filter_mode="part-aware",
        min_observation_frame_coverage=0.75,
        min_observation_joint_coverage=0.5,
        part_thresholds={"left_wrist_coverage": 0.4},
        min_usable_annotation_count=10,
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "format_version": 3,
                    "stage": "fixed_usable_annotation_manifest",
                    "split": "train",
                    "mapping_sha256": file_sha256(mapping),
                    "annotations_sha256": file_sha256(annotations),
                    "takes_sha256": file_sha256(takes),
                    "calibration_manifest_sha256": "a" * 64,
                    "preflight_contract": contract.to_dict(),
                    "spatial_frame_contract": DEFAULT_SPATIAL_FRAME_CONTRACT.to_dict(),
                    "num_annotations": 1,
                },
                "entries": [
                    {
                        "annotation_key": "take|10|5.000000|6.000000",
                        "take_uid": "take",
                        "step_unique_id": 10,
                        "label_id": 0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    _, entries = load_usable_annotation_manifest(
        manifest,
        expected_split="train",
        expected_mapping_sha256=file_sha256(mapping),
        expected_annotations_sha256=file_sha256(annotations),
        expected_takes_sha256=file_sha256(takes),
        expected_contract=contract,
    )
    assert entries[0].step_unique_id == 10
    with pytest.raises(ValueError, match="annotations_sha256"):
        load_usable_annotation_manifest(manifest, expected_annotations_sha256="wrong")


def test_calibration_byte_change_invalidates_old_manifest(tmp_path: Path) -> None:
    calibration = tmp_path / "gopro_calibs.csv"
    calibration.write_bytes(
        (Path(__file__).parent / "fixtures/ego_exo4d/gopro_calibs.csv").read_bytes()
    )
    sample = SimpleNamespace(
        group=SimpleNamespace(segment=SimpleNamespace(take_uid="take")),
        horizons=(
            SimpleNamespace(exo_calibration=calibration, exo_camera="cam02"),
        ),
    )
    old_hash = calibration_manifest_sha256([sample])
    manifest = tmp_path / "manifest.json"
    contract = CorePreflightContract(
        required_horizons=(0.5, 1.0, 2.0, 4.0),
        observation_frames=60,
        model_fps=15,
        source_pose_fps=30,
        pose_filter_mode="legacy",
        min_observation_frame_coverage=0.75,
        min_observation_joint_coverage=0.5,
        part_thresholds={},
        min_usable_annotation_count=10,
    )
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "format_version": 3,
                    "stage": "fixed_usable_annotation_manifest",
                    "split": "train",
                    "mapping_sha256": "a" * 64,
                    "annotations_sha256": "b" * 64,
                    "takes_sha256": "c" * 64,
                    "calibration_manifest_sha256": old_hash,
                    "preflight_contract": contract.to_dict(),
                    "spatial_frame_contract": DEFAULT_SPATIAL_FRAME_CONTRACT.to_dict(),
                    "num_annotations": 0,
                },
                "entries": [],
            }
        ),
        encoding="utf-8",
    )
    calibration.write_bytes(calibration.read_bytes() + b"\n")
    new_hash = calibration_manifest_sha256([sample])
    assert old_hash != new_hash
    with pytest.raises(ValueError, match="calibration_manifest_sha256"):
        load_usable_annotation_manifest(
            manifest,
            expected_calibration_manifest_sha256=new_hash,
        )


def test_annotation_group_requires_all_four_ordered_horizons() -> None:
    segment = KeystepSegment(
        take_uid="take-1",
        take_name="take-1",
        scenario="test",
        start_time=10.0,
        end_time=11.0,
        step_unique_id=1,
        label_id=0,
        step_name="step",
    )
    complete = build_anticipation_windows(
        [segment], observation_seconds=4, horizons=(4.0, 0.5, 2.0, 1.0)
    )
    groups = build_annotation_groups(complete)
    assert len(groups) == 1
    assert [window.horizon for window in groups[0].windows] == [0.5, 1.0, 2.0, 4.0]
    assert build_annotation_groups(complete[:-1]) == []


def test_part_pose_audit_distinguishes_nose_from_root_and_limbs() -> None:
    values = torch.zeros(4, 17, 3)
    nose_only = torch.zeros(4, 17, dtype=torch.bool)
    nose_only[:, 0] = True
    pose = SampledPose(values, nose_only, (0, 1, 2, 3))
    quality = observation_pose_quality(pose)
    assert quality["frame_any_joint_coverage"] == 1
    assert quality["root_support_coverage"] == 0
    assert not observation_pose_passes(
        pose,
        mode="part-aware",
        part_thresholds={"root_support_coverage": 0.5},
    )

    rooted = nose_only.clone()
    rooted[:, (11, 12)] = True
    quality = observation_pose_quality(SampledPose(values, rooted, (0, 1, 2, 3)))
    assert quality["bilateral_hip_coverage"] == 1
    assert quality["root_support_coverage"] == 1


def test_short_action_keeps_requested_axis_and_censors_unavailable_suffix() -> None:
    segment = KeystepSegment(
        take_uid="take-1",
        take_name="take-1",
        scenario="cooking",
        start_time=5.0,
        end_time=5.6,
        step_unique_id=1,
        label_id=0,
        step_name="short action",
    )
    window = build_anticipation_windows([segment], observation_seconds=4, horizons=(0.5,))[0]
    assert window.teacher_start == 4.0
    assert window.teacher_search_start == 4.5
    assert window.teacher_requested_end == 6.0
    assert window.teacher_end == 5.6
    timeline = build_teacher_timeline(window, fps=10)
    assert len(timeline.timestamps) == 21
    assert timeline.search_start_index == 5
    assert timeline.boundary_index == 10
    assert sum(timeline.valid) == 17
    assert timeline.valid[-1] is False


def test_rejects_horizon_that_overlaps_onset_search_teacher() -> None:
    segment = KeystepSegment(
        take_uid="take-1",
        take_name="take-1",
        scenario="cooking",
        start_time=5.0,
        end_time=6.0,
        step_unique_id=1,
        label_id=0,
        step_name="step",
    )
    with pytest.raises(ValueError, match="overlap"):
        build_anticipation_windows([segment], observation_seconds=4, horizons=(0.25,))
    with pytest.raises(ValueError, match="finite"):
        build_anticipation_windows([segment], observation_seconds=4, horizons=(float("nan"),))


def test_pose_audit_checks_window_frames_not_only_file_existence(tmp_path: Path) -> None:
    segment = KeystepSegment(
        take_uid="take-1",
        take_name="take-1",
        scenario="cooking",
        start_time=5.0,
        end_time=5.6,
        step_unique_id=1,
        label_id=0,
        step_name="step",
    )
    window = build_anticipation_windows([segment], observation_seconds=4, horizons=(0.5,))
    pose_dir = tmp_path / "pose"
    pose_dir.mkdir()

    joint_names = (
        "nose",
        "left-eye",
        "right-eye",
        "left-ear",
        "right-ear",
        "left-shoulder",
        "right-shoulder",
        "left-elbow",
        "right-elbow",
        "left-wrist",
        "right-wrist",
        "left-hip",
        "right-hip",
        "left-knee",
        "right-knee",
        "left-ankle",
        "right-ankle",
    )

    def annotation(frames: list[int], names: tuple[str, ...]) -> dict[str, list[dict]]:
        joints = {name: {"x": 0.0, "y": 0.0, "z": 0.0} for name in names}
        return {str(frame): [{"annotation3D": joints}] for frame in frames}

    pose_path = pose_dir / "take-1.json"
    pose_path.write_text(json.dumps(annotation(list(range(40, 51)), ("nose",))), encoding="utf-8")
    nose_only = audit_egopose_coverage(
        window, pose_dir, fps=10, min_baseline_frames=4, max_gap_frames=2
    )
    assert nose_only["teacher_windows_with_any_3d"] == 1
    assert nose_only["teacher_usable_windows"] == 0
    assert nose_only["teacher_root_usable_windows"] == 0

    pose_path.write_text(json.dumps(annotation(list(range(40, 51)), joint_names)), encoding="utf-8")
    covered = audit_egopose_coverage(
        window, pose_dir, fps=10, min_baseline_frames=4, max_gap_frames=2
    )
    assert covered["teacher_usable_windows"] == 1
    assert covered["teacher_usable_all_required_parts"] == 1

    shoulder_frames = annotation(
        list(range(40, 51)),
        tuple(name for name in joint_names if "hip" not in name),
    )
    shoulder_frames.update(annotation([40], joint_names))
    pose_path.write_text(json.dumps(shoulder_frames), encoding="utf-8")
    better_covered_shoulders = audit_egopose_coverage(
        window, pose_dir, fps=10, min_baseline_frames=4, max_gap_frames=2
    )
    assert better_covered_shoulders["teacher_usable_all_required_parts"] == 1

    sparse_frames = list(range(40, 46)) + [50, 51, 52]
    pose_path.write_text(json.dumps(annotation(sparse_frames, joint_names)), encoding="utf-8")
    sparse = audit_egopose_coverage(
        window, pose_dir, fps=10, min_baseline_frames=4, max_gap_frames=2
    )
    assert sparse["teacher_windows_with_pose_file"] == 1
    assert sparse["teacher_windows_with_search"] == 1
    assert sparse["teacher_windows_with_bounded_search_gaps"] == 0
    assert sparse["teacher_usable_windows"] == 0


def test_timestamp_to_frame_uses_half_up_rounding() -> None:
    assert timestamp_to_frame(0.05, 10) == 1


def test_real_annotation_adapters_resolve_streams_and_pose(tmp_path: Path) -> None:
    takes_path = tmp_path / "takes.json"
    takes_path.write_text(
        json.dumps(
            [
                {
                    "take_uid": "take-1",
                    "take_name": "cooking-1",
                    "root_dir": "takes/cooking-1",
                    "is_dropped": False,
                    "best_exo": "cam02",
                    "frame_aligned_videos": {
                        "aria01": {"rgb": {"relative_path": "frame_aligned_videos/aria01.mp4"}},
                        "cam02": {"0": {"relative_path": "frame_aligned_videos/cam02.mp4"}},
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    streams = load_take_streams(takes_path)["take-1"]
    assert streams.best_exo_camera == "cam02"
    assert streams.ego_camera == "aria01"
    original_streams = load_take_streams(takes_path, downscaled="")["take-1"]
    assert original_streams.exo_video == Path("takes/cooking-1/frame_aligned_videos/cam02.mp4")

    pose_path = tmp_path / "pose.json"
    pose_path.write_text(
        json.dumps(
            {
                "120": [
                    {
                        "annotation3D": {"nose": {"x": 1.0, "y": 2.0, "z": 3.0}},
                        "annotation2D": {"cam02": {"nose": {"x": 1920.0, "y": 1080.0}}},
                    }
                ],
                "123": [
                    {
                        "annotation3D": {"nose": {"x": 4.0, "y": 5.0, "z": 6.0}},
                        "annotation2D": {"cam02": {"nose": {"x": 3840.0, "y": 2160.0}}},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    camera_path = tmp_path / "camera.json"
    camera_path.write_text(
        json.dumps(
            {
                "cam02": {
                    "camera_intrinsics": [
                        [1000.0, 0.0, 1920.0],
                        [0.0, 1000.0, 1080.0],
                        [0.0, 0.0, 1.0],
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    timestamps = (4.0, 4.1, 4.2)
    pose3d = load_egopose_3d(pose_path, timestamps)
    pose2d = load_egopose_2d(pose_path, camera_path, timestamps, camera="cam02")
    assert pose3d.source_frames == (120, 123, None)
    assert pose3d.values[1, 0].tolist() == [4.0, 5.0, 6.0]
    assert pose2d.values[0, 0].tolist() == [0.0, 0.0, 1.0]

    segment = KeystepSegment(
        take_uid="take-1",
        take_name="cooking-1",
        scenario="cooking",
        start_time=5.0,
        end_time=6.0,
        step_unique_id=1,
        label_id=0,
        step_name="step",
    )
    body_dir = tmp_path / "body"
    camera_dir = tmp_path / "camera"
    body_dir.mkdir()
    camera_dir.mkdir()
    (body_dir / "take-1.json").touch()
    (camera_dir / "take-1.json").touch()
    manifest = build_sample_manifest(
        build_anticipation_windows([segment], observation_seconds=4, horizons=(0.5,)),
        {"take-1": streams},
        data_root=tmp_path,
        body_pose_dir=body_dir,
        camera_pose_dir=camera_dir,
        require_pose=True,
    )
    assert manifest[0].exo_video == tmp_path / streams.exo_video


def test_build_sample_manifest_materializes_calibration_path(tmp_path: Path) -> None:
    segment = KeystepSegment(
        take_uid="take-1",
        take_name="take-1",
        scenario="cooking",
        start_time=5.0,
        end_time=6.0,
        step_unique_id=1,
        label_id=0,
        step_name="step",
    )
    stream = TakeStreams(
        take_uid="take-1",
        take_name="take-1",
        best_exo_camera="cam01",
        ego_camera="aria01",
        exo_video=Path("takes/take-1/exo.mp4"),
        ego_video=Path("takes/take-1/ego.mp4"),
        exo_calibration=Path("captures/capture-1/trajectory/gopro_calibs.csv"),
    )

    sample = build_sample_manifest(
        build_anticipation_windows([segment], observation_seconds=4, horizons=(0.5,)),
        {"take-1": stream},
        data_root=tmp_path,
        body_pose_dir=tmp_path,
        camera_pose_dir=tmp_path,
    )[0]

    assert sample.exo_video == tmp_path / stream.exo_video
    assert sample.ego_video == tmp_path / stream.ego_video
    assert sample.exo_calibration == tmp_path / stream.exo_calibration


def test_build_sample_manifest_does_not_double_prefix_absolute_paths(tmp_path: Path) -> None:
    segment = KeystepSegment(
        take_uid="take-1",
        take_name="take-1",
        scenario="cooking",
        start_time=5.0,
        end_time=6.0,
        step_unique_id=1,
        label_id=0,
        step_name="step",
    )
    stream = TakeStreams(
        take_uid="take-1",
        take_name="take-1",
        best_exo_camera="cam01",
        ego_camera="aria01",
        exo_video=tmp_path / "exo.mp4",
        ego_video=tmp_path / "ego.mp4",
        exo_calibration=tmp_path / "gopro_calibs.csv",
    )

    sample = build_sample_manifest(
        build_anticipation_windows([segment], observation_seconds=4, horizons=(0.5,)),
        {"take-1": stream},
        data_root=tmp_path / "data",
        body_pose_dir=tmp_path,
        camera_pose_dir=tmp_path,
    )[0]

    assert sample.exo_video == stream.exo_video
    assert sample.ego_video == stream.ego_video
    assert sample.exo_calibration == stream.exo_calibration


def test_pose_only_preflight_is_independent_of_calibration_availability(
    tmp_path: Path,
) -> None:
    body_dir = tmp_path / "body"
    body_dir.mkdir()
    body_pose = body_dir / "take-1.json"
    body_pose.write_text(
        json.dumps(
            {
                str(frame): [
                    {"annotation2D": {"cam02": {"nose": {"x": 9999.0, "y": 9999.0}}}}
                ]
                for frame in (3, 4)
            }
        ),
        encoding="utf-8",
    )
    segment = KeystepSegment(
        take_uid="take-1",
        take_name="take-1",
        scenario="cooking",
        start_time=5.0,
        end_time=6.0,
        step_unique_id=1,
        label_id=0,
        step_name="step",
    )
    calibration = tmp_path / "gopro_calibs.csv"
    sample = build_sample_manifest(
        build_anticipation_windows([segment], observation_seconds=4, horizons=(0.5,)),
        {
            "take-1": TakeStreams(
                take_uid="take-1",
                take_name="take-1",
                best_exo_camera="cam02",
                ego_camera="aria01",
                exo_video=Path("exo.mp4"),
                ego_video=Path("ego.mp4"),
                exo_calibration=calibration,
            )
        },
        data_root=tmp_path,
        body_pose_dir=body_dir,
        camera_pose_dir=tmp_path / "missing-camera-pose",
    )[0]

    without_calibration = load_observation_pose_coverage(
        sample, num_frames=2, model_fps=1, source_pose_fps=1
    )
    calibration.touch()
    with_calibration = load_observation_pose_coverage(
        sample, num_frames=2, model_fps=1, source_pose_fps=1
    )

    assert torch.equal(without_calibration.valid, with_calibration.valid)
    assert without_calibration.source_frames == with_calibration.source_frames
    assert without_calibration.valid[:, 0].all()


def test_annotation_specific_future_ego_camera_uses_exact_stream(tmp_path: Path) -> None:
    streams = TakeStreams(
        take_uid="take-1",
        take_name="take-1",
        best_exo_camera="cam02",
        ego_camera="aria01",
        exo_video=Path("exo.mp4"),
        ego_video=Path("aria01_214-1.mp4"),
        ego_videos={
            "aria01": Path("aria01_214-1.mp4"),
            "aria02": Path("aria02_214-1.mp4"),
        },
    )
    segment = KeystepSegment(
        take_uid="take-1",
        take_name="take-1",
        scenario="cooking",
        start_time=5.0,
        end_time=6.0,
        step_unique_id=1,
        label_id=0,
        step_name="step",
        ego_view="train/covid_07_6/start0.85598_end33.20377_aria02_214-1.mp4",
    )

    sample = build_sample_manifest(
        build_anticipation_windows([segment], observation_seconds=4, horizons=(0.5,)),
        {"take-1": streams},
        data_root=tmp_path,
        body_pose_dir=tmp_path,
        camera_pose_dir=tmp_path,
    )[0]

    assert sample.ego_camera == "aria02"
    assert sample.ego_video == tmp_path / "aria02_214-1.mp4"


def test_future_ego_stream_resolution_requires_one_verified_match() -> None:
    videos = {
        "aria01": Path("take/aria01_214-1.mp4"),
        "aria02": Path("take/aria02_214-1.mp4"),
    }
    assert (
        resolve_annotation_ego_stream(
            "train/take/start0_end1_aria03_214-1.mp4", videos
        )
        is None
    )
    assert resolve_annotation_ego_stream(None, videos) is None
    assert resolve_annotation_ego_stream(None, {"aria01": videos["aria01"]}) == (
        "aria01",
        videos["aria01"],
    )
    assert (
        resolve_annotation_ego_stream(
            "start0_end1_aria02_214-1.mp4",
            {"first": videos["aria02"], "second": videos["aria02"]},
        )
        is None
    )


def test_ambiguous_future_ego_camera_is_unavailable_without_fallback(tmp_path: Path) -> None:
    streams = TakeStreams(
        take_uid="take-1",
        take_name="take-1",
        best_exo_camera="cam02",
        ego_camera="aria01",
        exo_video=Path("exo.mp4"),
        ego_video=Path("aria01.mp4"),
        ego_videos={"aria01": Path("aria01.mp4"), "aria02": Path("aria02.mp4")},
    )
    segment = KeystepSegment(
        take_uid="take-1",
        take_name="take-1",
        scenario="cooking",
        start_time=5.0,
        end_time=6.0,
        step_unique_id=1,
        label_id=0,
        step_name="step",
    )

    sample = build_sample_manifest(
        build_anticipation_windows([segment], observation_seconds=4, horizons=(0.5,)),
        {"take-1": streams},
        data_root=tmp_path,
        body_pose_dir=tmp_path,
        camera_pose_dir=tmp_path,
    )[0]

    assert sample.ego_camera is None
    assert sample.ego_video is None


def test_future_ego_teacher_canvas_collates_different_source_resolutions() -> None:
    batch = default_collate(
        [
            future_ego_teacher_canvas(torch.ones(3, 3, 12, 20)),
            future_ego_teacher_canvas(torch.ones(3, 3, 20, 12)),
        ]
    )
    assert batch.shape == (2, 3, 3, 224, 224)


def test_future_ego_teacher_canvas_collates_valid_and_missing() -> None:
    valid = future_ego_teacher_canvas(torch.ones(3, 3, 12, 20))
    missing = torch.zeros_like(valid)
    batch = default_collate([valid, missing])
    assert batch.shape == (2, 3, 3, 224, 224)
    assert batch[1].sum() == 0


def test_annotation_future_ego_teacher_stacks_four_horizons() -> None:
    teacher = future_ego_teacher_canvas(torch.ones(3, 3, 12, 20))
    assert torch.stack([teacher] * 4).shape == (4, 3, 3, 224, 224)


def test_pose_audit_maps_10_fps_timeline_to_30_fps_source(tmp_path: Path) -> None:
    segment = KeystepSegment(
        take_uid="take-1",
        take_name="take-1",
        scenario="cooking",
        start_time=5.0,
        end_time=5.6,
        step_unique_id=1,
        label_id=0,
        step_name="step",
    )
    pose_dir = tmp_path / "pose"
    pose_dir.mkdir()
    joints = {
        name: {"x": 0.0, "y": 0.0, "z": 0.0}
        for name in (
            "nose",
            "left-eye",
            "right-eye",
            "left-ear",
            "right-ear",
            "left-shoulder",
            "right-shoulder",
            "left-elbow",
            "right-elbow",
            "left-wrist",
            "right-wrist",
            "left-hip",
            "right-hip",
            "left-knee",
            "right-knee",
            "left-ankle",
            "right-ankle",
        )
    }
    (pose_dir / "take-1.json").write_text(
        json.dumps({str(frame): [{"annotation3D": joints}] for frame in range(120, 169, 3)}),
        encoding="utf-8",
    )
    report = audit_egopose_coverage(
        build_anticipation_windows([segment], observation_seconds=4, horizons=(0.5,)),
        pose_dir,
        fps=10,
        source_fps=30,
        max_source_frame_delta=1,
        min_baseline_frames=4,
        min_search_frames=2,
        max_gap_frames=2,
    )
    assert report["teacher_usable_all_required_parts"] == 1


def test_raw_annotations_require_official_label_mapping(tmp_path: Path) -> None:
    annotations = {
        "annotations": {
            "take-1": {
                "take_uid": "take-1",
                "take_name": "cooking_1",
                "scenario": "cooking",
                "segments": [
                    {
                        "start_time": 5.0,
                        "end_time": 6.0,
                        "step_unique_id": 1567,
                        "step_name": "Stir the mixture",
                    },
                    {
                        "start_time": 7.0,
                        "end_time": 8.0,
                        "step_unique_id": 9999,
                        "step_name": "Not in the benchmark",
                    },
                ],
            }
        }
    }
    annotation_path = tmp_path / "annotations.json"
    annotation_path.write_text(json.dumps(annotations), encoding="utf-8")
    mapping_path = tmp_path / "label_mapping.csv"
    mapping_path.write_text(
        "label_id,step_unique_id,step_name\n0,1567,Stir the mixture\n",
        encoding="utf-8",
    )

    unmapped = load_keystep_segments(annotation_path)
    with pytest.raises(ValueError, match="label mapping"):
        _ = unmapped[0].target_id

    stream = TakeStreams(
        take_uid="take-1",
        take_name="cooking_1",
        best_exo_camera="cam01",
        ego_camera="aria01",
        exo_video=Path("exo.mp4"),
        ego_video=Path("ego.mp4"),
    )
    with pytest.raises(ValueError, match="label_id"):
        build_sample_manifest(
            build_anticipation_windows(unmapped, observation_seconds=4, horizons=(0.5,)),
            {"take-1": stream},
            data_root=tmp_path,
            body_pose_dir=tmp_path,
            camera_pose_dir=tmp_path,
        )

    mapping = load_label_mapping(mapping_path)
    mapped = load_keystep_segments(annotation_path, label_mapping=mapping)
    assert len(mapped) == 1
    assert mapped[0].target_id == 0


def test_official_mapping_builds_and_validates_text_prototypes(tmp_path: Path) -> None:
    mapping_path = tmp_path / "label_mapping.csv"
    mapping_path.write_text(
        "label_id,step_unique_id,step_name\n0,10,Pour water\n1,12,Open drawer\n",
        encoding="utf-8",
    )
    assert load_label_mapping(mapping_path) == {10: 0, 12: 1}
    descriptions = load_label_descriptions(mapping_path)
    assert descriptions == {0: ("Pour water",), 1: ("Open drawer",)}
    descriptions[0] += ("Pour liquid into a container",)

    def encode(prompts: list[str]) -> torch.Tensor:
        encoded = torch.zeros(len(prompts), 4)
        for index, prompt in enumerate(prompts):
            encoded[index, index if "drawer" not in prompt else 3] = 1
        return encoded

    prototypes = build_action_text_prototypes(descriptions, encode)
    assert prototypes.shape == (2, 4)
    assert torch.allclose(prototypes.norm(dim=-1), torch.ones(2))
    prototype_path = tmp_path / "prototypes.pt"
    torch.save(
        {
            "prototypes": prototypes,
            "metadata": {
                "format_version": 2,
                "model": "test",
                "revision": "fixed",
                "pooling": "mean",
                "prompt_template": "a person will {action}",
                "num_classes": 2,
                "semantic_dim": 4,
                "mapping_sha256": file_sha256(mapping_path),
            },
        },
        prototype_path,
    )
    loaded = load_action_text_prototypes(prototype_path, num_classes=2, semantic_dim=4)
    assert torch.allclose(loaded, prototypes)

    legacy_path = tmp_path / "legacy.pt"
    torch.save(prototypes, legacy_path)
    with pytest.raises(ValueError, match="legacy"):
        load_action_text_prototypes(legacy_path, num_classes=2, semantic_dim=4)


def test_offline_detections_create_multi_object_patch_targets() -> None:
    detections = (
        torch.tensor([[1.0, 1.0, 5.0, 5.0, 0.9], [11.0, 11.0, 15.0, 15.0, 0.8]]),
        torch.tensor([[1.0, 1.0, 5.0, 5.0, 0.1]]),
    )
    target = detections_to_patch_targets(
        detections, image_size=(16, 16), grid_size=(2, 2), min_confidence=0.25
    )
    assert target["mask"].shape == (2, 2, 2)
    assert torch.allclose(target["mask"][0], torch.tensor([[0.9, 0.0], [0.0, 0.8]]))
    assert target["valid"].tolist() == [True, False]
    assert torch.allclose(target["confidence"], torch.tensor([0.9, 0.0]))
    assert target["image_size"].tolist() == [16, 16]
    assert target["grid_size"].tolist() == [2, 2]

    frames = torch.rand(2, 3, 16, 16)
    generated = generate_interaction_object_target(
        frames,
        ("cup", "drawer"),
        lambda _frames, _prompts: detections,
        sample_key="take-1|1|5.000000|0.500000",
        scout_timestamps=(1.0, 2.0),
        grid_size=(2, 2),
    )
    assert torch.equal(generated["mask"], target["mask"])


def test_grounding_positive_mask_excludes_padding() -> None:
    target = detections_to_patch_targets(
        (torch.tensor([[0.0, 0.0, 16.0, 16.0, 0.9]]),),
        image_size=(16, 16),
        grid_size=(2, 2),
        valid_patch_mask=torch.tensor([[False, True], [False, True]]),
    )

    assert target["mask"][0, :, 0].sum() == 0
    assert target["mask"][0, :, 1].gt(0).all()


def test_interaction_target_artifact_is_versioned_and_self_consistent(tmp_path: Path) -> None:
    key = "take-1|1|5.000000|0.500000"
    target = {
        "mask": torch.tensor([[[0.8, 0.0], [0.0, 0.0]]]),
        "valid": torch.tensor([True]),
        "confidence": torch.tensor([0.8]),
        "image_size": torch.tensor([28, 28]),
        "grid_size": torch.tensor([2, 2]),
        "sample_key": key,
        "scout_timestamps": torch.tensor([1.0], dtype=torch.float64),
        "prompts": ("cup",),
        "source": "test",
        "detector_model": "detector",
        "detector_revision": "revision",
        "min_stability_iou": 0.5,
        "min_confidence": 0.35,
    }
    metadata = {
        "detector_model": "detector",
        "detector_revision": "revision",
        "box_threshold": 0.15,
        "text_threshold": 0.2,
        "min_confidence": 0.35,
        "min_stability_iou": 0.5,
        "resize_scale": 0.9,
        "brightness_scale": 0.85,
        "mapping_sha256": "a" * 64,
        "prompts_sha256": "b" * 64,
        "annotations_sha256": "c" * 64,
        "takes_sha256": "d" * 64,
        "calibration_manifest_sha256": "e" * 64,
        "observation_frames": 60,
        "model_fps": 15.0,
        "scout_frames": 1,
        "patch_size": 14,
        "horizons": [0.5],
        "spatial_frame_contract": DEFAULT_SPATIAL_FRAME_CONTRACT.to_dict(),
    }
    path = tmp_path / "targets.pt"
    torch.save({"format_version": 4, "metadata": metadata, "targets": {key: target}}, path)
    targets, loaded_metadata = load_interaction_target_artifact(path)
    assert targets[key]["confidence"].item() == pytest.approx(0.8)
    assert loaded_metadata == metadata

    legacy = tmp_path / "legacy_targets.pt"
    torch.save({key: target}, legacy)
    with pytest.raises(ValueError, match="legacy"):
        load_interaction_target_artifact(legacy)

    old_spatial_version = tmp_path / "v2_targets.pt"
    torch.save(
        {"format_version": 3, "metadata": metadata, "targets": {key: target}},
        old_spatial_version,
    )
    with pytest.raises(ValueError, match="version"):
        load_interaction_target_artifact(old_spatial_version)


def test_detection_stability_downweights_boxes_that_move_under_perturbations() -> None:
    predictions = iter(
        (
            (torch.tensor([[0.0, 0.0, 8.0, 8.0, 0.9]]),),
            (torch.tensor([[0.0, 0.0, 8.0, 8.0, 0.9]]),),
            (torch.tensor([[1.875, 1.0, 8.875, 8.0, 0.9]]),),
        )
    )
    stable = stable_text_detections(
        torch.rand(1, 3, 16, 16),
        ("cup",),
        lambda _frames, _prompts: next(predictions),
    )
    assert stable[0][0, 4] == pytest.approx(0.7)


def test_detection_stability_rejects_a_high_confidence_box_that_moves() -> None:
    predictions = iter(
        (
            (torch.tensor([[1.0, 1.0, 8.0, 8.0, 0.99]]),),
            (torch.tensor([[5.0, 0.0, 13.0, 8.0, 0.99]]),),
            (torch.tensor([[0.0, 0.0, 8.0, 8.0, 0.99]]),),
        )
    )
    stable = stable_text_detections(
        torch.rand(1, 3, 16, 16),
        ("cup",),
        lambda _frames, _prompts: next(predictions),
    )
    assert stable[0][0, 4] == 0


def test_detection_stability_uses_real_centered_scale_and_inverse_box_mapping() -> None:
    seen = []
    predictions = iter(
        (
            (torch.tensor([[0.0, 0.0, 8.0, 8.0, 0.9]]),),
            (torch.tensor([[0.0, 0.0, 8.0, 8.0, 0.9]]),),
            (torch.tensor([[4.0, 4.0, 8.0, 8.0, 0.9]]),),
        )
    )

    def detector(frames: torch.Tensor, _prompts: tuple[str, ...]):
        seen.append(frames.clone())
        return next(predictions)

    stable = stable_text_detections(
        torch.ones(1, 3, 16, 16),
        ("cup",),
        detector,
        resize_scale=0.5,
    )
    assert torch.allclose(seen[1], torch.full_like(seen[1], 0.85))
    assert seen[2][..., :4, :].sum() == 0
    assert seen[2][..., 4:12, 4:12].min() == 1
    assert stable[0][0, 4] == pytest.approx(0.9)


def test_dataset_joins_rgb_pose_teachers_labels_and_object_masks(tmp_path: Path) -> None:
    segment = KeystepSegment(
        take_uid="take-1",
        take_name="cooking-1",
        scenario="cooking",
        start_time=5.0,
        end_time=6.0,
        step_unique_id=1,
        label_id=0,
        step_name="Pour water",
    )
    stream = TakeStreams(
        take_uid="take-1",
        take_name="cooking-1",
        best_exo_camera="cam02",
        ego_camera="aria01",
        exo_video=Path("exo.mp4"),
        ego_video=Path("ego.mp4"),
    )
    pose_dir = tmp_path / "pose"
    camera_dir = tmp_path / "camera"
    pose_dir.mkdir()
    camera_dir.mkdir()
    joint_names = (
        "nose",
        "left-eye",
        "right-eye",
        "left-ear",
        "right-ear",
        "left-shoulder",
        "right-shoulder",
        "left-elbow",
        "right-elbow",
        "left-wrist",
        "right-wrist",
        "left-hip",
        "right-hip",
        "left-knee",
        "right-knee",
        "left-ankle",
        "right-ankle",
    )
    pose_payload = {}
    for frame in range(25):
        pose_payload[str(frame)] = [
            {
                "annotation2D": {"cam02": {name: {"x": 8.0, "y": 8.0} for name in joint_names}},
                "annotation3D": {
                    name: {"x": frame / 100, "y": 0.0, "z": 1.0} for name in joint_names
                },
            }
        ]
    (pose_dir / "take-1.json").write_text(json.dumps(pose_payload), encoding="utf-8")
    (camera_dir / "take-1.json").write_text(
        json.dumps(
            {
                "cam02": {
                    "camera_intrinsics": [
                        [1.0, 0.0, 8.0],
                        [0.0, 1.0, 8.0],
                        [0.0, 0.0, 1.0],
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    sample = build_sample_manifest(
        build_anticipation_windows([segment], observation_seconds=4, horizons=(0.5,)),
        {"take-1": stream},
        data_root=tmp_path,
        body_pose_dir=pose_dir,
        camera_pose_dir=camera_dir,
        require_pose=True,
    )[0]
    observation_times = build_observation_timestamps(sample.window, num_frames=12, fps=4)
    scout_timestamps = torch.tensor(observation_times, dtype=torch.float64).index_select(
        0, scout_frame_indices(12, 2)
    )
    target = {
        "mask": torch.tensor([[[1.0, 0], [0, 0]], [[0, 0], [0, 0]]]),
        "valid": torch.tensor([True, False]),
        "confidence": torch.tensor([0.9, 0.0]),
        "image_size": torch.tensor([16, 16]),
        "grid_size": torch.tensor([2, 2]),
        "sample_key": interaction_target_key(sample),
        "scout_timestamps": scout_timestamps,
    }

    def video_reader(
        _path: str | Path, timestamps: tuple[float, ...]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.full((len(timestamps), 3, 16, 16), 0.5), torch.ones(
            len(timestamps), dtype=torch.bool
        )

    mapping = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6}
    dataset = EgoExo4DAnticipationDataset(
        [sample],
        label_mapping=mapping,
        class_text_embeddings=torch.eye(7, 8),
        num_classes=7,
        interaction_targets={interaction_target_key(sample): target},
        observation_frames=12,
        model_fps=4,
        teacher_fps=4,
        source_pose_fps=4,
        scout_frames=2,
        video_reader=video_reader,
    )
    item = dataset[0]
    assert item["exo_video"].shape == (12, 3, 16, 16)
    assert item["scene_patch_valid"].shape == (1, 1)
    assert item["scene_patch_valid"].all()
    assert item["tracked_pose"].shape == (12, 17, 3)
    assert item["future_pose2d"].shape == (9, 17, 2)
    assert item["future_pose3d"].shape == (9, 17, 3)
    assert item["future_ego_video"].shape == (5, 3, 224, 224)
    assert item["future_pose3d_boundary_index"] == 4
    assert item["future_pose3d_search_start_index"] == 2
    assert item["future_pose2d_search_start_index"] == 2
    assert item["interaction_object_valid"].tolist() == [True, False]
    assert torch.allclose(item["interaction_object_confidence"], torch.tensor([0.9, 0.0]))

    batch = next(iter(DataLoader(dataset, batch_size=1)))
    assert batch["exo_video"].shape == (1, 12, 3, 16, 16)
    assert batch["target"].tolist() == [0]

    without_grounding = EgoExo4DAnticipationDataset(
        [sample],
        label_mapping=mapping,
        class_text_embeddings=torch.eye(7, 8),
        num_classes=7,
        observation_frames=12,
        model_fps=4,
        teacher_fps=4,
        source_pose_fps=4,
        scout_frames=2,
        video_reader=video_reader,
    )[0]
    assert "interaction_object_mask" not in without_grounding

    partial_grounding = EgoExo4DAnticipationDataset(
        [sample],
        label_mapping=mapping,
        class_text_embeddings=torch.eye(7, 8),
        num_classes=7,
        interaction_targets={},
        observation_frames=12,
        model_fps=4,
        teacher_fps=4,
        source_pose_fps=4,
        scout_frames=2,
        video_reader=video_reader,
    )[0]
    assert not partial_grounding["interaction_object_valid"].any()
    assert partial_grounding["interaction_object_mask"].shape == (2, 1, 1)

    target["scout_timestamps"] = scout_timestamps + 0.1
    with pytest.raises(ValueError, match="timestamps"):
        dataset[0]
