#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CONFIG_FILE="${SFA_ENV_FILE:-$SCRIPT_DIR/autodl.env}"

if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "AutoDL config is unavailable: $CONFIG_FILE" >&2
  exit 2
fi

set -a
source "$CONFIG_FILE"
set +a

if [[ ! -x "$PROJECT_PYTHON" ]]; then
  echo "Python is unavailable: $PROJECT_PYTHON" >&2
  exit 2
fi

mkdir -p \
  "$EGOEXO_DATA_ROOT" \
  "$SFA_ARTIFACTS_DIR" \
  "$SFA_RUNS_DIR" \
  "$SFA_LOGS_DIR" \
  "$PIP_CACHE_DIR" \
  "$TORCH_HOME" \
  "$HF_HOME" \
  "$XDG_CACHE_HOME" \
  "$TMPDIR"

cd "$REPO_ROOT"
"$PROJECT_PYTHON" -m pip install --upgrade pip setuptools wheel
"$PROJECT_PYTHON" -m pip install -r requirements.txt
"$PROJECT_PYTHON" -m pip install --no-deps -e .

"$PROJECT_PYTHON" - <<'PY'
import sys

import torch
import torchvision

expected = ("2.8.0", "0.23.0", "12.8")
actual = (
    torch.__version__.split("+")[0],
    torchvision.__version__.split("+")[0],
    torch.version.cuda,
)
if actual != expected:
    raise SystemExit(f"Unexpected PyTorch stack: expected {expected}, got {actual}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable")
print(
    "AutoDL environment ready:",
    sys.version.split()[0],
    torch.__version__,
    torchvision.__version__,
    torch.cuda.get_device_name(0),
)
PY
