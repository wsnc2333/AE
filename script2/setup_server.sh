#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/script2/server_python.sh"
echo "Using $PYTHON_BIN"
if ! "$PYTHON_BIN" -m pip --version; then
    echo "pip is missing for $PYTHON_BIN. Activate an environment with pip, or install python3-pip for Ubuntu's system Python." >&2
    exit 1
fi
"$PYTHON_BIN" -m pip install -r "$ROOT/script2/requirements-server.txt"
"$PYTHON_BIN" "$ROOT/script2/server.py" setup-code
"$PYTHON_BIN" "$ROOT/script2/server.py" check --env-only
