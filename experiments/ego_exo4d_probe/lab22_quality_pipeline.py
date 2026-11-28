from __future__ import annotations

import argparse
import getpass
import os
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Iterable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PROBE_SCRIPT = Path(__file__).with_name("lab22_probe.py")


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not key or not key.replace("_", "").isalnum() or key[0].isdigit():
            raise ValueError(f"Invalid .env entry on line {line_number}")
        os.environ.setdefault(key, value.strip().strip("'\""))


def resolve_executable(configured: str | None, fallback: str) -> str:
    value = configured or fallback
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate
    if candidate.is_file():
        return str(candidate.resolve())
    found = shutil.which(value)
    if found is not None:
        return found
    raise SystemExit(f"Executable is unavailable: {value}")


def parse_args() -> argparse.Namespace:
    data_root = os.environ.get("EGOEXO_DATA_ROOT")
    parser = argparse.ArgumentParser(
        description="Download the minimal Ego-Exo4D metadata and build a quality report"
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(data_root) if data_root else None,
        required=data_root is None,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("LAB22_QUALITY_OUTPUT_DIR", "artifacts/lab22_quality")),
    )
    parser.add_argument("--min-count", type=int, default=int(os.environ.get("LAB22_MIN_COUNT", "10")))
    parser.add_argument(
        "--download",
        action="store_true",
        help="perform the download after the mandatory dry run",
    )
    return parser.parse_args()


def lab22_commands(lab22: str, data_root: Path) -> tuple[list[str], list[str], list[str]]:
    base = [
        lab22,
        "download",
        "egoexo4d",
        "-o",
        str(data_root),
        "--parts",
        "annotations",
        "metadata",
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
    verify = [
        lab22,
        "verify",
        str(data_root),
        "--parts",
        "annotations",
        "metadata",
        "--benchmarks",
        "keystep",
        "egopose",
        "--splits",
        "train",
        "val",
        "--checksum",
    ]
    return [*base, "--dry-run"], base, verify


def _run(command: list[str], *, env: dict[str, str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"$ {' '.join(command)}\n")
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            stream.write(line)
        return_code = process.wait()
        if return_code:
            raise subprocess.CalledProcessError(return_code, command)


def _bundle(output_dir: Path, files: Iterable[Path]) -> Path:
    bundle = output_dir / "lab22_quality_bundle.tar.gz"
    with tarfile.open(bundle, "w:gz") as archive:
        for path in files:
            if path.is_file():
                archive.add(path, arcname=path.relative_to(output_dir))
    return bundle


def main() -> None:
    configured_env = os.environ.get("SFA_ENV_FILE")
    if configured_env:
        load_env_file(Path(configured_env).expanduser())
    load_env_file(REPO_ROOT / ".env")
    args = parse_args()
    if args.min_count < 1:
        raise ValueError("min-count must be positive")
    lab22 = resolve_executable(os.environ.get("LAB22_BIN"), "lab22")
    project_python = resolve_executable(os.environ.get("PROJECT_PYTHON"), sys.executable)

    api_key = os.environ.get("LAB22_API_KEY") or getpass.getpass("Lab22 API key: ")
    if not api_key:
        raise SystemExit("A Lab22 API key is required")
    env = dict(os.environ)
    env["LAB22_API_KEY"] = api_key
    project_env = dict(env)
    project_env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(REPO_ROOT / "src"), project_env.get("PYTHONPATH")))
    )

    data_root = args.data_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    log = output_dir / "pipeline.log"

    dry_run, download, verify = lab22_commands(lab22, data_root)
    _run([lab22, "datasets"], env=env, log=log)
    _run(dry_run, env=env, log=log)
    if not args.download:
        raise SystemExit("Dry run complete. Re-run with --download after checking its size.")
    _run(download, env=env, log=log)
    _run(verify, env=env, log=log)

    probe_output = output_dir / "lab22_probe.json"
    _run(
        [
            project_python,
            str(PROBE_SCRIPT),
            "--data-root",
            str(data_root),
            "--output",
            str(probe_output),
        ],
        env=project_env,
        log=log,
    )

    mapping = output_dir / "candidate_label_mapping.csv"
    _run(
        [
            project_python,
            str(REPO_ROOT / "prepare.py"),
            "label-mapping",
            "--train-annotations",
            str(data_root / "annotations/keystep_train.json"),
            "--output",
            str(mapping),
            "--min-count",
            str(args.min_count),
        ],
        env=project_env,
        log=log,
    )
    _run(
        [
            project_python,
            str(REPO_ROOT / "prepare.py"),
            "select-takes",
            "--data-root",
            str(data_root),
            "--label-mapping",
            str(mapping),
            "--output-dir",
            str(output_dir),
            "--min-count",
            str(args.min_count),
        ],
        env=project_env,
        log=log,
    )

    included = [
        path
        for pattern in ("*.json", "*.csv", "*.txt", "*.log")
        for path in output_dir.glob(pattern)
    ]
    bundle = _bundle(output_dir, included)
    print(f"Quality report ready: {bundle}")


if __name__ == "__main__":
    main()
