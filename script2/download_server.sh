#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Examples: bash script2/download_server.sh vgg
#           bash script2/download_server.sh coco --data-root /data/adain
#           bash script2/download_server.sh wikiart --data-root /data/adain --archive /data/wikiart.zip
exec "${PYTHON_BIN:-python}" "$ROOT/script2/server.py" download "$@"
