#!/usr/bin/env bash
set -euo pipefail
# Uses the same static Ampere arrays and pykt environment as submit_all.sh.
# Retain this existing wrapper's batch-size behavior; GPU policy changes no training defaults.
exec bash "$(dirname "$0")/submit_all.sh" --batch-size "${BATCH_SIZE:-8}" "$@"
