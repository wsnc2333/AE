#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
"$PYTHON_BIN" -m pip install -r "$ROOT/script2/requirements-server.txt"
"$PYTHON_BIN" "$ROOT/script2/server.py" setup-code
"$PYTHON_BIN" "$ROOT/script2/server.py" check --env-only
