#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/script2/server_python.sh"
unset PYTHONHOME PYTHONPATH
"$PYTHON_BIN" "$ROOT/script2/create_venv.py"
export VIRTUAL_ENV="$ROOT/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
PYTHON_BIN="$VIRTUAL_ENV/bin/python"
echo "Using $PYTHON_BIN"
"$PYTHON_BIN" -m pip install -r "$ROOT/script2/requirements-server.txt"

# Install a matching PyTorch pair inside the venv, leaving system packages alone.
if ! "$PYTHON_BIN" -c 'import torch, torchvision; assert torch.version.cuda' 2>/dev/null; then
    "$PYTHON_BIN" -m pip install uv
    "$VIRTUAL_ENV/bin/uv" pip install --python "$PYTHON_BIN" \
        --torch-backend="${UV_TORCH_BACKEND:-auto}" --reinstall-package torch \
        --reinstall-package torchvision torch torchvision
fi
"$PYTHON_BIN" "$ROOT/script2/server.py" setup-code
"$PYTHON_BIN" "$ROOT/script2/server.py" check --env-only
