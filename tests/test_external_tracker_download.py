from __future__ import annotations

from pathlib import Path

import pytest

from experiments.ego_exo4d_probe.download_external_tracker_subset import load_exact_paths


def test_load_exact_paths_requires_one_video_and_calibration_per_take(tmp_path: Path) -> None:
    paths = tmp_path / "paths.txt"
    paths.write_text(
        "takes/take-a/frame_aligned_videos/downscaled/448/cam01.mp4\n"
        "takes/take-a/trajectory/gopro_calibs.csv\n",
        encoding="utf-8",
    )

    assert load_exact_paths(paths) == (
        "takes/take-a/frame_aligned_videos/downscaled/448/cam01.mp4",
        "takes/take-a/trajectory/gopro_calibs.csv",
    )


@pytest.mark.parametrize(
    "content",
    (
        "../secret\n",
        "takes/take-a/trajectory/open_loop_trajectory.csv\n",
        "takes/take-a/frame_aligned_videos/downscaled/448/cam01.mp4\n",
    ),
)
def test_load_exact_paths_rejects_unsafe_or_incomplete_plans(
    tmp_path: Path, content: str
) -> None:
    paths = tmp_path / "paths.txt"
    paths.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError):
        load_exact_paths(paths)
