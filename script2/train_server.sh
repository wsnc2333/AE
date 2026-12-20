#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$ROOT/data/adain}"
source "$ROOT/script2/server_python.sh"
cd "$ROOT"
"$PYTHON_BIN" "$ROOT/script2/server.py" check --data-root "$DATA_ROOT"
exec "$PYTHON_BIN" -u "$ROOT/script2/train_adain.py" \
  --content-dir "$DATA_ROOT/train2014" \
  --style-dir "$DATA_ROOT/wikiart" \
  --max-iter 10000 --batch-size "${BATCH_SIZE:-4}" --workers "${WORKERS:-2}" "$@"
