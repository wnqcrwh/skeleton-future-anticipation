from __future__ import annotations

from pathlib import Path

from skeleton_future_anticipation import prepare, training


def test_training_cli_uses_shared_runtime_roots(monkeypatch, tmp_path: Path) -> None:
    data_root = tmp_path / "data/ego_exo4d"
    runs_dir = tmp_path / "runs"
    monkeypatch.setenv("EGOEXO_DATA_ROOT", str(data_root))
    monkeypatch.setenv("SFA_RUNS_DIR", str(runs_dir))
    monkeypatch.setenv("DINOV2_REVISION", "0" * 40)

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
            "--train-tracked-pose-dir",
            "train_tracks",
            "--val-tracked-pose-dir",
            "val_tracks",
            "--prototypes",
            "prototypes.pt",
        ]
    )

    assert args.data_root == data_root
    assert args.output_dir == runs_dir / "default"
    assert args.workers == 4
    assert args.dinov2_revision == "0" * 40
    assert args.precision == "bf16"
    assert args.experiment_variant == "full"


def test_prepare_cli_uses_shared_runtime_roots(monkeypatch, tmp_path: Path) -> None:
    data_root = tmp_path / "data/ego_exo4d"
    monkeypatch.setenv("EGOEXO_DATA_ROOT", str(data_root))

    args = prepare.parse_args(
        [
            "final-mapping",
            "--takes",
            "takes.json",
            "--candidate-label-mapping",
            "candidate.csv",
            "--train-annotations",
            "train.json",
            "--tracked-pose-dir",
            "tracks",
            "--output",
            "final.csv",
        ]
    )

    assert args.data_root == data_root
