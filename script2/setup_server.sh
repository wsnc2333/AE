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

# pip and uv have separate index settings. Scope overrides to this setup process.
if [[ -n "${PYPI_MIRROR:-}" ]]; then
    export PIP_INDEX_URL="$PYPI_MIRROR"
    export UV_DEFAULT_INDEX="$PYPI_MIRROR"
    unset UV_INDEX_URL
fi
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"
export UV_HTTP_CONNECT_TIMEOUT="${UV_HTTP_CONNECT_TIMEOUT:-30}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
export UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-5}"
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-2}"
"$PYTHON_BIN" -m pip install -r "$ROOT/script2/requirements-server.txt"

# Install a matching PyTorch pair inside the venv, leaving system packages alone.
if ! "$PYTHON_BIN" -c 'import torch, torchvision; assert torch.version.cuda' 2>/dev/null; then
    "$PYTHON_BIN" -m pip install uv
    # Only replace an existing broken or CPU-only pair. A first install that
    # timed out can reuse complete wheels already in the uv cache.
    reinstall=()
    if "$PYTHON_BIN" -c 'from importlib.util import find_spec; import sys; sys.exit(not (find_spec("torch") or find_spec("torchvision")))'; then
        reinstall=(--reinstall-package torch --reinstall-package torchvision)
    fi
    "$VIRTUAL_ENV/bin/uv" pip install --python "$PYTHON_BIN" \
        --torch-backend="${UV_TORCH_BACKEND:-auto}" "${reinstall[@]}" torch torchvision
fi
"$PYTHON_BIN" "$ROOT/script2/server.py" setup-code
"$PYTHON_BIN" "$ROOT/script2/server.py" check --env-only
