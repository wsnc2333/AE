#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/script2/server_python.sh"
exec "$PYTHON_BIN" "$ROOT/script2/server.py" check "$@"
