import json
from pathlib import Path

import pytest

from skeleton_future_anticipation.ego_exo4d import (
    KeystepSegment,
    audit_egopose_coverage,
    build_anticipation_windows,
    build_teacher_timeline,
    load_keystep_segments,
    load_label_mapping,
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
