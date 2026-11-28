from __future__ import annotations

import importlib.util
import os
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "experiments/ego_exo4d_probe/lab22_quality_pipeline.py"
)
SPEC = importlib.util.spec_from_file_location("lab22_quality_pipeline", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
pipeline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pipeline)


def test_lab22_commands_select_only_metadata_and_annotations(tmp_path: Path) -> None:
    dry_run, download, verify = pipeline.lab22_commands("lab22", tmp_path)

    assert "--dry-run" in dry_run
    assert download[-9:] == [
        "--benchmarks",
        "keystep",
        "egopose",
        "--splits",
        "train",
        "val",
        "--version",
        "v2",
        "-y",
    ]
    assert verify[-7:] == [
        "--benchmarks",
        "keystep",
        "egopose",
        "--splits",
        "train",
        "val",
        "--checksum",
    ]
    assert all(
        not token.startswith("l22_sk_")
        for command in (dry_run, download, verify)
        for token in command
    )


def test_load_env_file_preserves_existing_environment(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# local configuration\nLAB22_API_KEY=file-key\nEGOEXO_DATA_ROOT='data/custom'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LAB22_API_KEY", "shell-key")
    monkeypatch.delenv("EGOEXO_DATA_ROOT", raising=False)

    pipeline.load_env_file(env_file)

    assert os.environ["LAB22_API_KEY"] == "shell-key"
    assert os.environ["EGOEXO_DATA_ROOT"] == "data/custom"


def test_load_env_file_accepts_shared_runtime_paths(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / "autodl.env"
    env_file.write_text(
        "EGOEXO_DATA_ROOT=/root/autodl-tmp/sfa/data/ego_exo4d\n"
        "SFA_RUNS_DIR=/root/autodl-tmp/sfa/runs\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("EGOEXO_DATA_ROOT", raising=False)
    monkeypatch.delenv("SFA_RUNS_DIR", raising=False)

    pipeline.load_env_file(env_file)

    assert os.environ["EGOEXO_DATA_ROOT"].endswith("/data/ego_exo4d")
    assert os.environ["SFA_RUNS_DIR"].endswith("/runs")


def test_resolve_executable_accepts_repo_relative_path(
    tmp_path: Path, monkeypatch
) -> None:
    executable = tmp_path / "bin/tool"
    executable.parent.mkdir()
    executable.write_text("", encoding="utf-8")
    monkeypatch.setattr(pipeline, "REPO_ROOT", tmp_path)

    assert pipeline.resolve_executable("bin/tool", "unused") == str(executable.resolve())
