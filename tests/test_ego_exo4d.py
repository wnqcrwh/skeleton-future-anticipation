import json
from pathlib import Path

import pytest

from skeleton_future_anticipation.ego_exo4d import (
    KeystepSegment,
    audit_egopose_coverage,
    build_anticipation_windows,
    build_sample_manifest,
    build_teacher_timeline,
    load_egopose_2d,
    load_egopose_3d,
    load_keystep_segments,
    load_label_mapping,
    load_take_streams,
    timestamp_to_frame,
)


def test_official_keystep_schema_builds_causal_windows() -> None:
    fixture = (
        Path(__file__).parents[1]
        / "experiments/ego_exo4d_probe/sample/keystep_segment_train.json"
    )
    segments = load_keystep_segments(fixture)
    windows = build_anticipation_windows(
        segments, observation_seconds=4.0, horizons=(0.5, 1.0, 2.0)
    )

    assert len(segments) == 3
    assert len(windows) == 5
    assert all(window.observation_end < window.segment.start_time for window in windows)
    assert all(window.teacher_start == window.segment.start_time - 1.0 for window in windows)
    assert all(
        window.teacher_search_start == window.segment.start_time - 0.5
        for window in windows
    )
    assert all(window.teacher_end <= window.teacher_requested_end for window in windows)
    assert segments[1].target_id == 12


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
    window = build_anticipation_windows(
        [segment], observation_seconds=4, horizons=(0.5,)
    )[0]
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
        build_anticipation_windows(
            [segment], observation_seconds=4, horizons=(0.25,)
        )
    with pytest.raises(ValueError, match="finite"):
        build_anticipation_windows(
            [segment], observation_seconds=4, horizons=(float("nan"),)
        )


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
    window = build_anticipation_windows(
        [segment], observation_seconds=4, horizons=(0.5,)
    )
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
        joints = {
            name: {"x": 0.0, "y": 0.0, "z": 0.0} for name in names
        }
        return {str(frame): [{"annotation3D": joints}] for frame in frames}

    pose_path = pose_dir / "take-1.json"
    pose_path.write_text(
        json.dumps(annotation(list(range(40, 51)), ("nose",))), encoding="utf-8"
    )
    nose_only = audit_egopose_coverage(
        window, pose_dir, fps=10, min_baseline_frames=4, max_gap_frames=2
    )
    assert nose_only["teacher_windows_with_any_3d"] == 1
    assert nose_only["teacher_usable_windows"] == 0
    assert nose_only["teacher_root_usable_windows"] == 0

    pose_path.write_text(
        json.dumps(annotation(list(range(40, 51)), joint_names)), encoding="utf-8"
    )
    covered = audit_egopose_coverage(
        window, pose_dir, fps=10, min_baseline_frames=4, max_gap_frames=2
    )
    assert covered["teacher_usable_windows"] == 1
    assert covered["teacher_usable_all_required_parts"] == 1
    long_onset = audit_egopose_coverage(
        window,
        pose_dir,
        fps=10,
        min_baseline_frames=4,
        min_duration_seconds=0.5,
        max_gap_frames=2,
    )
    assert long_onset["teacher_usable_windows"] == 0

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
    pose_path.write_text(
        json.dumps(annotation(sparse_frames, joint_names)), encoding="utf-8"
    )
    sparse = audit_egopose_coverage(
        window, pose_dir, fps=10, min_baseline_frames=4, max_gap_frames=2
    )
    assert sparse["teacher_windows_with_pose_file"] == 1
    assert sparse["teacher_windows_with_search"] == 1
    assert sparse["teacher_windows_with_contiguous_search"] == 0
    assert sparse["teacher_usable_windows"] == 0

    short_gap_frames = [frame for frame in range(40, 53) if frame != 46]
    pose_path.write_text(
        json.dumps(annotation(short_gap_frames, joint_names)), encoding="utf-8"
    )
    short_gap = audit_egopose_coverage(
        window, pose_dir, fps=10, min_baseline_frames=4, max_gap_frames=2
    )
    assert short_gap["teacher_windows_with_search"] == 1
    assert short_gap["teacher_windows_with_contiguous_search"] == 0
    assert short_gap["teacher_usable_windows"] == 0

    lost_head_joints: dict[str, list[dict]] = {}
    for frame in range(40, 57):
        names = joint_names
        if frame >= 46:
            names = tuple(
                name for name in joint_names if name not in {"right-eye", "right-ear"}
            )
        lost_head_joints.update(annotation([frame], names))
    pose_path.write_text(json.dumps(lost_head_joints), encoding="utf-8")
    fixed_set = audit_egopose_coverage(
        window, pose_dir, fps=10, min_baseline_frames=4, max_gap_frames=2
    )
    assert fixed_set["teacher_usable_by_part"]["head"] == 0
    assert fixed_set["teacher_usable_by_part"]["torso"] == 1


def test_timestamp_to_frame_uses_half_up_rounding() -> None:
    assert timestamp_to_frame(0.05, 10) == 1


def test_real_egopose_cadence_uses_separate_source_and_sample_rates(
    tmp_path: Path,
) -> None:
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
    windows = build_anticipation_windows(
        [segment], observation_seconds=4, horizons=(0.5,)
    )
    names = (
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
    joints = {name: {"x": 0.0, "y": 0.0, "z": 0.0} for name in names}
    pose_dir = tmp_path / "pose"
    pose_dir.mkdir()
    (pose_dir / "take-1.json").write_text(
        json.dumps(
            {
                str(frame): [{"annotation3D": joints}]
                for frame in range(120, 169, 3)
            }
        ),
        encoding="utf-8",
    )

    report = audit_egopose_coverage(
        windows,
        pose_dir,
        fps=10,
        source_fps=30,
        max_source_frame_delta=1,
        min_baseline_frames=4,
        max_gap_frames=2,
    )

    assert report["teacher_usable_all_required_parts"] == 1


def test_real_annotation_adapters_resolve_streams_and_named_pose(tmp_path: Path) -> None:
    takes = [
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
    takes_path = tmp_path / "takes.json"
    takes_path.write_text(json.dumps(takes), encoding="utf-8")
    streams = load_take_streams(takes_path)["take-1"]
    assert streams.best_exo_camera == "cam02"
    assert streams.exo_video == Path(
        "takes/cooking-1/frame_aligned_videos/downscaled/448/cam02.mp4"
    )

    pose_path = tmp_path / "pose.json"
    pose_path.write_text(
        json.dumps(
            {
                "120": [
                    {
                        "annotation3D": {"nose": {"x": 1.0, "y": 2.0, "z": 3.0}},
                        "annotation2D": {
                            "cam02": {"nose": {"x": 1920.0, "y": 1080.0}}
                        },
                    }
                ],
                "123": [
                    {
                        "annotation3D": {"nose": {"x": 4.0, "y": 5.0, "z": 6.0}},
                        "annotation2D": {
                            "cam02": {"nose": {"x": 3840.0, "y": 2160.0}}
                        },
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
    pose2d = load_egopose_2d(
        pose_path, camera_path, timestamps, camera="cam02"
    )

    assert pose3d.source_frames == (120, 123, None)
    assert pose3d.valid[:, 0].tolist() == [True, True, False]
    assert pose3d.values[1, 0].tolist() == [4.0, 5.0, 6.0]
    assert pose2d.values[0, 0].tolist() == [0.0, 0.0, 1.0]
    assert pose2d.values[1, 0].tolist() == [1.0, 1.0, 1.0]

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
    camera_dir = tmp_path / "cameras"
    body_dir.mkdir()
    camera_dir.mkdir()
    (body_dir / "take-1.json").touch()
    (camera_dir / "take-1.json").touch()
    manifest = build_sample_manifest(
        build_anticipation_windows(
            [segment], observation_seconds=4, horizons=(0.5,)
        ),
        {"take-1": streams},
        data_root=tmp_path,
        body_pose_dir=body_dir,
        camera_pose_dir=camera_dir,
    )
    assert manifest[0].label_id == 0
    assert manifest[0].exo_video == tmp_path / streams.exo_video
    assert manifest[0].window.observation_end == 4.5
    (body_dir / "take-1.json").unlink()
    assert len(
        build_sample_manifest(
            [manifest[0].window],
            {"take-1": streams},
            data_root=tmp_path,
            body_pose_dir=body_dir,
            camera_pose_dir=camera_dir,
        )
    ) == 1
    assert not build_sample_manifest(
        [manifest[0].window],
        {"take-1": streams},
        data_root=tmp_path,
        body_pose_dir=body_dir,
        camera_pose_dir=camera_dir,
        require_pose=True,
    )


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
                    }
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
    with pytest.raises(ValueError, match="label_mapping"):
        _ = unmapped[0].target_id

    mapping = load_label_mapping(mapping_path)
    mapped = load_keystep_segments(annotation_path, label_mapping=mapping)
    assert mapped[0].target_id == 0


def test_keystep_loader_rejects_invalid_top_level_and_label(tmp_path: Path) -> None:
    path = tmp_path / "annotations.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(TypeError, match="top-level object"):
        load_keystep_segments(path)

    path.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "take_uid": "take-1",
                        "take_name": "take-1",
                        "start_time": 5.0,
                        "end_time": 6.0,
                        "step_unique_id": 1,
                        "label_id": -1,
                        "step_name": "step",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-negative"):
        load_keystep_segments(path)
    assert load_keystep_segments(path, skip_invalid=True) == []
