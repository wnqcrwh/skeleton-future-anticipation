from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from experiments.ego_exo4d_probe.build_manual_qc import (
    ReviewCandidate,
    _draw_pose,
    _load_quality_by_take,
    select_review_candidates,
)


def candidate(index: int, split: str = "train") -> ReviewCandidate:
    return ReviewCandidate(
        split=split,
        annotation_key=f"take-{index}|{index}|1.000000|2.000000",
        take_uid=f"take-{index}",
        step_unique_id=index,
        label_id=index % 7,
        step_name=f"step {index}",
        start_time=1,
        end_time=2,
        median_confidence=index / 100,
        identity_link=(100 - index) / 100,
        jitter=index / 10,
        hand_coverage=(index % 11) / 10,
        sample=Mock(),
    )


def test_manual_qc_selection_is_unique_stratified_and_deterministic() -> None:
    candidates = [candidate(index, "train" if index % 3 else "val") for index in range(80)]

    selected = select_review_candidates(candidates, per_risk=3, random_count=9, seed=7)
    repeated = select_review_candidates(candidates, per_risk=3, random_count=9, seed=7)

    assert [(name, item.take_uid) for name, item in selected] == [
        (name, item.take_uid) for name, item in repeated
    ]
    assert len(selected) == 21
    assert len({item.take_uid for _, item in selected}) == len(selected)
    assert {name for name, _ in selected} >= {
        "low_confidence",
        "low_identity_link",
        "high_jitter",
        "low_hand_coverage",
        "random_train",
        "random_val",
    }


def test_manual_qc_overlay_draws_valid_wholebody_points() -> None:
    cv2 = pytest.importorskip("cv2")
    frame = torch.zeros(3, 20, 30)
    pose = torch.zeros(133, 3)
    pose[[5, 7, 9], :2] = torch.tensor(((-0.5, 0.0), (0.0, 0.0), (0.5, 0.0)))
    pose[[5, 7, 9], 2] = 1

    overlay = _draw_pose(frame, pose, cv2)

    assert overlay.shape == (20, 30, 3)
    assert overlay.sum() > 0


def test_manual_qc_overlay_masks_dense_face_points() -> None:
    cv2 = pytest.importorskip("cv2")
    frame = torch.zeros(3, 20, 30)
    pose = torch.zeros(133, 3)
    pose[23:91, 2] = 1

    overlay = _draw_pose(frame, pose, cv2)

    assert overlay.sum() == 0


def test_manual_qc_loads_authoritative_per_take_sidecars(tmp_path: Path) -> None:
    for take_uid, confidence in (("take-a", 0.7), ("take-b", 0.8)):
        (tmp_path / f"{take_uid}.npz.json").write_text(
            json.dumps({"take_uid": take_uid, "quality": {"median_confidence": confidence}}),
            encoding="utf-8",
        )

    quality = _load_quality_by_take(tmp_path)

    assert quality == {
        "take-a": {"median_confidence": 0.7},
        "take-b": {"median_confidence": 0.8},
    }
