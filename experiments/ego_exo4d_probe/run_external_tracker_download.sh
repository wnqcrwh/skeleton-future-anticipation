#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

if [[ -n "${SFA_ENV_FILE:-}" && -f "$SFA_ENV_FILE" ]]; then
  set -a
  source "$SFA_ENV_FILE"
  set +a
fi

if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi

DATA_ROOT="${EGOEXO_DATA_ROOT:-data/ego_exo4d}"
OUTPUT_DIR="${LAB22_EXTERNAL_OUTPUT_DIR:-artifacts/lab22_external_tracker}"
LAB22="${LAB22_BIN:-lab22}"
PYTHON="${PROJECT_PYTHON:-python3}"
DOWNLOAD_PYTHON="${LAB22_PYTHON:-}"
MIN_COUNT="${LAB22_MIN_COUNT:-30}"
MAX_CLASSES="${LAB22_MAX_CLASSES:-100}"
TRAIN_PER_CLASS="${LAB22_TRAIN_ANNOTATIONS_PER_CLASS:-30}"
VAL_PER_CLASS="${LAB22_VAL_ANNOTATIONS_PER_CLASS:-10}"
TRACKER_WARMUP_SECONDS="${TRACKER_WARMUP_SECONDS:-1.0}"
WORKERS="${LAB22_WORKERS:-15}"
RUN_DOWNLOAD="${RUN_DOWNLOAD:-0}"

if [[ -z "$DOWNLOAD_PYTHON" ]]; then
  if "$PYTHON" -c 'import lab22' >/dev/null 2>&1; then
    DOWNLOAD_PYTHON="$PYTHON"
  elif [[ "$LAB22" == */lab22 && -x "${LAB22%/lab22}/python" ]]; then
    DOWNLOAD_PYTHON="${LAB22%/lab22}/python"
  else
    DOWNLOAD_PYTHON="$PYTHON"
  fi
fi

if [[ "$RUN_DOWNLOAD" != "0" && "$RUN_DOWNLOAD" != "1" ]]; then
  echo "RUN_DOWNLOAD must be 0 or 1" >&2
  exit 2
fi

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

metadata_ready=1
for required in \
  "$DATA_ROOT/.lab22/manifest.csv.gz" \
  "$DATA_ROOT/takes.json" \
  "$DATA_ROOT/annotations/keystep_train.json" \
  "$DATA_ROOT/annotations/keystep_val.json"; do
  if [[ ! -f "$required" ]]; then
    metadata_ready=0
  fi
done

if [[ "$metadata_ready" == "0" ]]; then
  metadata_command=(
    "$DOWNLOAD_PYTHON" experiments/ego_exo4d_probe/lab22_route.py
    download egoexo4d
    -o "$DATA_ROOT"
    --parts annotations metadata
    --benchmarks keystep
    --splits train val
    --version v2
  )
  if [[ "$RUN_DOWNLOAD" == "1" ]]; then
    "${metadata_command[@]}" -y
  else
    "${metadata_command[@]}" --dry-run
    echo "Metadata dry run complete. Re-run with RUN_DOWNLOAD=1 to continue."
    exit 0
  fi
fi

mkdir -p "$OUTPUT_DIR"
LABEL_MAPPING="$OUTPUT_DIR/candidate_label_mapping.csv"

"$PYTHON" prepare.py label-mapping \
  --train-annotations "$DATA_ROOT/annotations/keystep_train.json" \
  --output "$LABEL_MAPPING" \
  --min-count "$MIN_COUNT"

"$PYTHON" experiments/ego_exo4d_probe/select_external_tracker_takes.py \
  --data-root "$DATA_ROOT" \
  --label-mapping "$LABEL_MAPPING" \
  --output-dir "$OUTPUT_DIR" \
  --min-train-annotations "$MIN_COUNT" \
  --max-classes "$MAX_CLASSES" \
  --train-annotations-per-class "$TRAIN_PER_CLASS" \
  --val-annotations-per-class "$VAL_PER_CLASS" \
  --tracker-warmup-seconds "$TRACKER_WARMUP_SECONDS"

download_command=(
  "$DOWNLOAD_PYTHON" experiments/ego_exo4d_probe/download_external_tracker_subset.py
  --data-root "$DATA_ROOT"
  --exact-paths "$OUTPUT_DIR/external_tracker_exact_paths.txt"
  --workers "$WORKERS"
)
if [[ "$RUN_DOWNLOAD" == "1" ]]; then
  "${download_command[@]}" --download
else
  "${download_command[@]}"
fi
