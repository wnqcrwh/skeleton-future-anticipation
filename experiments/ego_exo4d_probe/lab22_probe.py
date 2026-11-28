from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from skeleton_future_anticipation.ego_exo4d import (  # noqa: E402
    build_annotation_groups,
    build_anticipation_windows,
    load_keystep_segments,
)


HORIZONS = (0.5, 1.0, 2.0, 4.0)
PRUNED_DIRECTORIES = {
    ".cache",
    ".git",
    ".venv",
    "__pycache__",
    "node_modules",
    "site-packages",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Locate a moved Ego-Exo4D mount and diagnose sample attrition on Lab22"
    )
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--search-root", type=Path, action="append", default=[])
    parser.add_argument("--max-search-depth", type=int, default=5)
    parser.add_argument("--max-directories", type=int, default=20_000)
    parser.add_argument("--output", type=Path, default=Path("lab22_probe.json"))
    return parser.parse_args()


def _candidate_search_roots(explicit: Iterable[Path]) -> list[Path]:
    candidates = list(explicit)
    for name in ("EGOEXO_DATA_ROOT", "EGOEXO_ROOT", "DATA_ROOT", "DATASET_ROOT"):
        value = os.environ.get(name)
        if value:
            candidates.append(Path(value))
    candidates.extend(
        (
            Path.cwd(),
            REPO_ROOT / "data",
            Path("/data"),
            Path("/datasets"),
            Path("/mnt"),
            Path("/workspace"),
        )
    )
    unique: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.expanduser().resolve()
        except OSError:
            continue
        if resolved.is_dir() and resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def discover_data_roots(
    search_roots: Iterable[Path], *, max_depth: int, max_directories: int
) -> list[Path]:
    if max_depth < 0 or max_directories < 1:
        raise ValueError("search limits must be positive")
    found: set[Path] = set()
    visited = 0
    stack = [(root, 0) for root in search_roots]
    while stack and visited < max_directories:
        directory, depth = stack.pop()
        visited += 1
        takes = directory / "takes.json"
        annotations = directory / "annotations"
        if takes.is_file() and (
            (annotations / "keystep_train.json").is_file()
            or (annotations / "keystep_val.json").is_file()
        ):
            found.add(directory.resolve())
            continue
        if depth >= max_depth:
            continue
        try:
            entries = list(os.scandir(directory))
        except OSError:
            continue
        for entry in entries:
            if entry.name in PRUNED_DIRECTORIES or entry.name.startswith("."):
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    stack.append((Path(entry.path), depth + 1))
            except OSError:
                continue
    return sorted(found)


def _git_revision() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _torch_environment() -> dict[str, Any]:
    try:
        import torch
        import torchvision
    except ImportError as error:
        return {"import_error": str(error)}
    return {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count(),
        "gpus": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
    }


def _count_json_files(path: Path) -> int | None:
    if not path.is_dir():
        return None
    try:
        return sum(1 for item in path.rglob("*.json") if item.is_file())
    except OSError:
        return None


def _split_report(data_root: Path, split: str) -> dict[str, Any]:
    annotations = data_root / f"annotations/keystep_{split}.json"
    body_pose = data_root / f"annotations/ego_pose/{split}/body/annotation"
    camera_pose = data_root / f"annotations/ego_pose/{split}/camera_pose"
    report: dict[str, Any] = {
        "annotations": str(annotations),
        "annotations_exist": annotations.is_file(),
        "body_pose_dir": str(body_pose),
        "body_pose_json_files": _count_json_files(body_pose),
        "camera_pose_dir": str(camera_pose),
        "camera_pose_json_files": _count_json_files(camera_pose),
    }
    if not annotations.is_file():
        return report

    segments = load_keystep_segments(annotations, skip_invalid=True)
    windows = build_anticipation_windows(
        segments,
        observation_seconds=4.0,
        horizons=HORIZONS,
    )
    per_horizon = Counter(window.horizon for window in windows)
    groups = build_annotation_groups(windows)
    raw_labels = Counter(segment.step_unique_id for segment in segments)
    report.update(
        {
            "valid_segments": len(segments),
            "unique_takes": len({segment.take_uid for segment in segments}),
            "unique_labels": len(raw_labels),
            "labels_with_at_least_10_raw_segments": sum(count >= 10 for count in raw_labels.values()),
            "causal_windows": len(windows),
            "windows_per_horizon": {
                str(horizon): per_horizon[horizon] for horizon in HORIZONS
            },
            "complete_four_horizon_annotation_groups": len(groups),
            "segments_lost_before_complete_grouping": len(segments) - len(groups),
            "top_raw_labels": raw_labels.most_common(20),
        }
    )
    return report


def inspect_data_root(data_root: Path) -> dict[str, Any]:
    return {
        "data_root": str(data_root),
        "takes_json_exists": (data_root / "takes.json").is_file(),
        "train": _split_report(data_root, "train"),
        "val": _split_report(data_root, "val"),
    }


def main() -> None:
    args = parse_args()
    if args.data_root is not None:
        roots = [args.data_root.expanduser().resolve()]
    else:
        search_roots = _candidate_search_roots(args.search_root)
        roots = discover_data_roots(
            search_roots,
            max_depth=args.max_search_depth,
            max_directories=args.max_directories,
        )

    report = {
        "environment": {
            "cwd": str(Path.cwd()),
            "repo_root": str(REPO_ROOT),
            "git_revision": _git_revision(),
            "python": sys.version,
            "platform": platform.platform(),
            **_torch_environment(),
        },
        "candidate_data_roots": [inspect_data_root(root) for root in roots],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not roots:
        raise SystemExit(
            "No Ego-Exo4D root found. Re-run with --search-root MOUNT or --data-root PATH."
        )


if __name__ == "__main__":
    main()
