#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/submit_all.sh" --batch-size "${BATCH_SIZE:-8}" "$@"
