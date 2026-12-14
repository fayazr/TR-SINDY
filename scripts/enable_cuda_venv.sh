#!/usr/bin/env bash
# Switch the local .venv PyTorch installation to an NVIDIA CUDA wheel index.
#
# Usage:
#   ./scripts/enable_cuda_venv.sh                                   # default: cu124
#   ./scripts/enable_cuda_venv.sh https://download.pytorch.org/whl/cu126
#   TR_TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu ./scripts/enable_cuda_venv.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="$ROOT/.venv/bin/python"
TORCH_INDEX_URL="${1:-${TR_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}}"
TORCH_SPEC="${TR_TORCH_SPEC:-torch}"

if [ ! -x "$VENV_PY" ]; then
  echo "ERROR: Local virtualenv not found at $ROOT/.venv." >&2
  echo "Create it first with: uv venv --python 3.12 .venv && uv pip install -p .venv -r requirements.txt" >&2
  exit 1
fi

echo "==> Switching $ROOT/.venv PyTorch to index: $TORCH_INDEX_URL ($TORCH_SPEC)..."
uv pip install --python "$VENV_PY" \
  --reinstall-package torch \
  --index-url "$TORCH_INDEX_URL" \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match \
  "$TORCH_SPEC"

echo "==> Verifying PyTorch & CUDA status in .venv..."
"$VENV_PY" -c "
import torch
print('torch version :', torch.__version__)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('cuda device   :', torch.cuda.get_device_name(0))
"
