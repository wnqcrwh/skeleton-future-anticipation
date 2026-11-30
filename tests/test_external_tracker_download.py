from __future__ import annotations

import socket
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.ego_exo4d_probe.download_external_tracker_subset import load_exact_paths
from experiments.ego_exo4d_probe.lab22_route import configure_r2_route


def test_download_script_supports_direct_execution() -> None:
    script = (
        Path(__file__).resolve().parents[1]
        / "experiments/ego_exo4d_probe/download_external_tracker_subset.py"
    )

    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "--exact-paths" in result.stdout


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
def test_load_exact_paths_rejects_unsafe_or_incomplete_plans(tmp_path: Path, content: str) -> None:
    paths = tmp_path / "paths.txt"
    paths.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError):
        load_exact_paths(paths)


def test_configure_r2_route_only_overrides_r2_hosts(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[object, object]] = []

    def fake_getaddrinfo(
        host: object,
        port: object,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[tuple[int, int, int, str, tuple[object, ...]]]:
        calls.append((host, port))
        return []

    monkeypatch.setattr(
        "experiments.ego_exo4d_probe.lab22_route._DEFAULT_GETADDRINFO",
        fake_getaddrinfo,
    )
    monkeypatch.setattr(socket, "getaddrinfo", socket.getaddrinfo)

    assert configure_r2_route("162.159.0.1")
    socket.getaddrinfo("bucket.r2.cloudflarestorage.com", 443)
    socket.getaddrinfo("lab22.ai", 443)

    assert calls == [("162.159.0.1", 443), ("lab22.ai", 443)]


def test_configure_r2_route_rejects_invalid_ip() -> None:
    with pytest.raises(ValueError):
        configure_r2_route("not-an-ip")
