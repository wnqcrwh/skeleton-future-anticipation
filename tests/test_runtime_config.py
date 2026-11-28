from __future__ import annotations

from pathlib import Path

from skeleton_future_anticipation import prepare, training


def test_training_cli_uses_shared_runtime_roots(monkeypatch, tmp_path: Path) -> None:
    data_root = tmp_path / "data/ego_exo4d"
    runs_dir = tmp_path / "runs"
    monkeypatch.setenv("EGOEXO_DATA_ROOT", str(data_root))
    monkeypatch.setenv("SFA_RUNS_DIR", str(runs_dir))

    args = training.parse_args(
        [
            "--takes",
            "takes.json",
            "--label-mapping",
            "labels.csv",
            "--train-annotations",
            "train.json",
            "--val-annotations",
            "val.json",
            "--train-usable-manifest",
            "train_manifest.json",
            "--val-usable-manifest",
            "val_manifest.json",
            "--train-body-pose-dir",
            "train_body",
            "--train-camera-pose-dir",
            "train_camera",
            "--val-body-pose-dir",
            "val_body",
            "--val-camera-pose-dir",
            "val_camera",
            "--prototypes",
            "prototypes.pt",
            "--dinov2-revision",
            "0" * 40,
        ]
    )

    assert args.data_root == data_root
    assert args.output_dir == runs_dir / "default"


def test_prepare_cli_uses_shared_runtime_roots(monkeypatch, tmp_path: Path) -> None:
    data_root = tmp_path / "data/ego_exo4d"
    artifacts_dir = tmp_path / "artifacts"
    monkeypatch.setenv("EGOEXO_DATA_ROOT", str(data_root))
    monkeypatch.setenv("SFA_ARTIFACTS_DIR", str(artifacts_dir))

    args = prepare.parse_args(["select-takes", "--label-mapping", "labels.csv"])

    assert args.data_root == data_root
    assert args.output_dir == artifacts_dir
