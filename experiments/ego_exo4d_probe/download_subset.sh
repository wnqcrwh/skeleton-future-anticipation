#!/usr/bin/env bash
set -euo pipefail

# This file is configuration plus commands. It is a dry run unless RUN_DOWNLOAD=1.
OUT="${EGOEXO_OUT:-data/ego_exo4d}"
MODE="${MODE:-metadata}"
EGOEXO="${EGOEXO_BIN:-egoexo}"

if [[ "${RUN_DOWNLOAD:-0}" != "1" ]]; then
  echo "Dry run: no data downloaded."
  echo "Set RUN_DOWNLOAD=1 MODE=metadata to fetch filtered annotations/metadata."
  echo "Set RUN_DOWNLOAD=1 MODE=subset TAKE_UIDS='uid1 uid2' to fetch 448p videos and calibration."
  exit 0
fi

command -v "$EGOEXO" >/dev/null || {
  echo "Missing egoexo CLI. Activate the Conda environment and install requirements.txt first." >&2
  exit 1
}

case "$MODE" in
  metadata)
    "$EGOEXO" -o "$OUT" \
      --parts annotations metadata \
      --benchmarks keystep egopose \
      --splits train val \
      --release v2 \
      -y
    ;;
  subset)
    [[ -n "${TAKE_UIDS:-}" ]] || {
      echo "TAKE_UIDS is required in subset mode." >&2
      exit 1
    }
    read -r -a UIDS <<< "$TAKE_UIDS"
    "$EGOEXO" -o "$OUT" \
      --parts downscaled_takes/448 take_trajectory \
      --views ego exo \
      --uids "${UIDS[@]}" \
      --release v2 \
      -y
    ;;
  *)
    echo "MODE must be metadata or subset." >&2
    exit 1
    ;;
esac
