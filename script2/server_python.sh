#!/usr/bin/env bash
# Shared by the server entry points. Respect an explicit interpreter or active environment.
if [[ -n "${PYTHON_BIN:-}" ]]; then
    candidates=("$PYTHON_BIN")
else
    candidates=()
    if [[ -n "${VIRTUAL_ENV:-}" ]]; then
        candidates+=("$VIRTUAL_ENV/bin/python")
    elif [[ -n "${CONDA_PREFIX:-}" ]]; then
        candidates+=("$CONDA_PREFIX/bin/python")
    fi
    candidates+=(python3 python)
fi

PYTHON_BIN=""
for candidate in "${candidates[@]}"; do
    if command -v "$candidate" >/dev/null 2>&1 &&
       "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
        PYTHON_BIN="$("$candidate" -c 'import sys; print(sys.executable)')"
        break
    fi
done
if [[ -z "$PYTHON_BIN" ]]; then
    echo "No usable Python 3.10+ found. Activate your PyTorch environment or set PYTHON_BIN=/path/to/python." >&2
    exit 1
fi
unset candidate candidates
