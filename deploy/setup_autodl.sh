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
# RTMLib incorrectly declares the CPU onnxruntime and GUI OpenCV packages as
# hard dependencies. Install it without dependencies because the compatible
# GPU/headless equivalents are pinned above.
"$PROJECT_PYTHON" -m pip install --no-deps rtmlib==0.0.16
"$PROJECT_PYTHON" -m pip install --no-deps -e .

"$PROJECT_PYTHON" - <<'PY'
import sys

import cv2
import onnxruntime
import rtmlib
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
if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
    raise SystemExit(
        f"ONNX Runtime CUDA provider is unavailable: {onnxruntime.get_available_providers()}"
    )
print(
    "AutoDL environment ready:",
    sys.version.split()[0],
    torch.__version__,
    torchvision.__version__,
    torch.cuda.get_device_name(0),
    cv2.__version__,
    getattr(rtmlib, "__version__", "0.0.16"),
)
PY
