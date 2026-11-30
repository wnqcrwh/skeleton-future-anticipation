from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path, PurePosixPath
from typing import Any

if __package__:
    from .lab22_route import configure_r2_route
else:
    from lab22_route import configure_r2_route

DATASET = "egoexo4d"
RELEASE = "v2"


def human_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")


def load_exact_paths(path: Path) -> tuple[str, ...]:
    paths = tuple(line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    if not paths or any(not item for item in paths) or len(paths) != len(set(paths)):
        raise ValueError("exact-path file must contain unique non-empty paths")

    by_take: dict[str, set[str]] = {}
    for item in paths:
        parsed = PurePosixPath(item)
        if parsed.is_absolute() or ".." in parsed.parts or len(parsed.parts) < 4:
            raise ValueError(f"unsafe manifest path: {item}")
        if parsed.parts[0] != "takes":
            raise ValueError(f"path is outside the takes tree: {item}")
        take_name = parsed.parts[1]
        suffix = "/".join(parsed.parts[2:])
        if suffix == "trajectory/gopro_calibs.csv":
            kind = "calibration"
        elif suffix.startswith("frame_aligned_videos/downscaled/448/") and parsed.suffix == ".mp4":
            kind = "video"
        else:
            raise ValueError(f"path is not a best-exo video or calibration: {item}")
        if kind in by_take.setdefault(take_name, set()):
            raise ValueError(f"take has more than one {kind} path: {take_name}")
        by_take[take_name].add(kind)
    incomplete = sorted(
        take for take, kinds in by_take.items() if kinds != {"video", "calibration"}
    )
    if incomplete:
        raise ValueError(f"takes without one video and one calibration: {incomplete[:5]}")
    return paths


def _lab22() -> dict[str, Any]:
    try:
        from lab22.api import PlatformClient, api_key_from_env
        from lab22.download import Downloader
        from lab22.state import Workspace, free_bytes, new_run_id
    except ImportError as error:
        raise SystemExit(
            "lab22==0.1.4 is required in this Python environment; "
            "run: python -m pip install lab22==0.1.4"
        ) from error
    return {
        "PlatformClient": PlatformClient,
        "api_key_from_env": api_key_from_env,
        "Downloader": Downloader,
        "Workspace": Workspace,
        "free_bytes": free_bytes,
        "new_run_id": new_run_id,
    }


class ProgressPrinter:
    def __init__(self) -> None:
        self.last_printed = 0.0

    def __call__(self, progress: Any) -> None:
        now = time.monotonic()
        if now - self.last_printed < 5 and progress.files_done < progress.files_total:
            return
        self.last_printed = now
        received = progress.bytes_received
        total = progress.bytes_total - progress.bytes_skipped
        print(
            f"downloaded {progress.files_done}/{progress.files_total} files, "
            f"{human_bytes(received)}/{human_bytes(max(total, 0))}",
            flush=True,
        )


def download_exact_subset(
    *,
    data_root: Path,
    exact_paths_file: Path,
    workers: int,
    download: bool,
) -> dict[str, int | str]:
    if workers < 1:
        raise ValueError("workers must be positive")
    configure_r2_route()
    exact_paths = load_exact_paths(exact_paths_file)
    lab22 = _lab22()
    run_id = lab22["new_run_id"]()
    workspace = lab22["Workspace"](str(data_root), run_id)
    if not workspace.has_manifest():
        raise FileNotFoundError(
            f"missing {data_root / '.lab22/manifest.csv.gz'}; run the Lab22 metadata step first"
        )
    header, manifest_rows = workspace.load_manifest()
    if header.dataset != DATASET or header.release != RELEASE:
        raise ValueError(
            f"expected {DATASET} {RELEASE} manifest, found {header.dataset} {header.release}"
        )
    rows_by_path = {row.path: row for row in manifest_rows}
    missing = sorted(set(exact_paths) - rows_by_path.keys())
    if missing:
        raise ValueError(
            f"{len(missing)} exact paths are absent from the saved manifest: {missing[:3]}"
        )
    selected = [rows_by_path[path] for path in exact_paths]

    client = None
    if download:
        client = lab22["PlatformClient"](lab22["api_key_from_env"](), run_id)
    downloader = lab22["Downloader"](
        client,
        DATASET,
        workspace,
        selected,
        workers=workers,
        on_progress=ProgressPrinter() if download else None,
    )
    pending = downloader.pending()
    to_check = downloader.to_check
    total_bytes = sum(row.size for row in selected)
    pending_bytes = sum(row.size for row in pending)
    report = {
        "selected_files": len(selected),
        "selected_bytes": total_bytes,
        "pending_files": len(pending),
        "pending_bytes": pending_bytes,
        "files_to_checksum": len(to_check),
        "checksum_bytes": sum(row.size for row in to_check),
    }
    print(
        f"exact Lab22 plan: {len(selected)} files, {human_bytes(total_bytes)} total; "
        f"{len(pending)} files, {human_bytes(pending_bytes)} still to fetch"
    )
    if to_check:
        print(
            f"existing files to verify first: {len(to_check)}, {human_bytes(report['checksum_bytes'])}"
        )
    if not download:
        print("dry run only; add --download to fetch these exact files")
        return report

    free = lab22["free_bytes"](str(data_root))
    required_free = pending_bytes + report["checksum_bytes"]
    if free is not None and free < required_free:
        raise OSError(
            f"not enough free disk: {human_bytes(free)} available, "
            f"up to {human_bytes(required_free)} required"
        )
    result = downloader.run()
    if not result.ok:
        failures = "; ".join(f"{item.path}: {item.reason}" for item in result.failures[:5])
        raise RuntimeError(f"download incomplete ({failures or 'interrupted'})")
    print(
        f"download complete: {result.progress.files_done} fetched, "
        f"{result.progress.files_skipped} already present"
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download only the best-exo 448p video and gopro calibration selected for the "
            "external-tracker experiment. The default is a dry run."
        )
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--exact-paths", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument("--download", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    download_exact_subset(
        data_root=args.data_root.expanduser().resolve(),
        exact_paths_file=args.exact_paths.expanduser().resolve(),
        workers=args.workers,
        download=args.download,
    )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
