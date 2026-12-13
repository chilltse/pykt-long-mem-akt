#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
[[ "${1:-}" == --run-dir && -n "${2:-}" ]] || { echo 'Usage: retry_failed.sh --run-dir DIR' >&2; exit 1; }
export BENCHMARK_RUN_DIR=$(cd "$2" && pwd)
export BENCHMARK_CODE_ROOT="${BENCHMARK_RUN_DIR}_code"
export BENCHMARK_CLUSTER_ENV="$ENV_FILE"
[[ -d "$BENCHMARK_CODE_ROOT" ]] || { echo 'Immutable code checkout not found' >&2; exit 1; }
cd "$BENCHMARK_CODE_ROOT"
ids=$(python - "$BENCHMARK_RUN_DIR" <<'PY'
import sys
from pathlib import Path
from pykt.benchmark.runtime import read,complete
print(','.join(str(t['task_id']) for t in read(Path(sys.argv[1])/'task_manifest.json') if not complete(t)))
PY
)
[[ -n "$ids" ]] || { echo 'All tasks complete'; exit 0; }
logs="${BENCHMARK_RUN_DIR}_logs";mkdir -p "$logs"
options=(); [[ -z "${SLURM_ACCOUNT:-}" ]] || options+=(--account="$SLURM_ACCOUNT")
[[ -z "${GPU_PARTITION:-}" ]] || options+=(--partition="$GPU_PARTITION")
[[ -z "${SLURM_QOS:-}" ]] || options+=(--qos="$SLURM_QOS")
# Use the original static assignment, including for incomplete pairs.
export BENCHMARK_HELPER_ROOT="$HERE"
export BENCHMARK_GPU_CHECKER="$HERE/check_gpu.py"
plan=$(python - "$BENCHMARK_RUN_DIR" "$ids" <<'PYPLAN'
import sys
from pathlib import Path
import os
sys.path.insert(0, os.environ['BENCHMARK_HELPER_ROOT'])
from gpu_plan import plan, configuration
import json
allowed, _, _ = configuration(os.environ)
root = Path(sys.argv[1])
wanted = set(map(int, sys.argv[2].split(',')))
original = Path(str(root) + '_logs/gpu_plan.tsv')
if original.exists():
    rows = [line.split() for line in original.read_text().splitlines()]
else:
    tasks = json.loads((root / 'task_manifest.json').read_text())
    width = len({t['model_name'] for t in tasks})
    rows = plan(len(tasks), width, os.environ)
covered = set()
for wave, gpu, limit, task_ids in rows:
    selected = [i for i in str(task_ids).split(',') if int(i) in wanted]
    if selected:
        if gpu not in allowed:
            raise ValueError(f'Original GPU type {gpu} is outside the configured whitelist')
        current = set(map(int, selected))
        if covered & current:
            raise ValueError('Duplicate task IDs in GPU plan')
        covered.update(current)
        print(gpu, limit, ','.join(selected))
if covered != wanted:
    raise ValueError('GPU plan does not cover all incomplete tasks')
PYPLAN
)
# Recovery arrays run serially, so their total concurrency cannot exceed the cap.
# Preserve original per-type quotas, but respect any newly lowered limits.
previous=""; retry_ids=()
while read -r type limit task_ids; do
  ((limit <= MAX_CONCURRENT_GPU_JOBS)) || limit=$MAX_CONCURRENT_GPU_JOBS
  cap=${MAX_CONCURRENT_GPU_JOBS_PER_ARRAY:-8}
  ((limit <= cap)) || limit=$cap
  dependency=(); [[ -z "$previous" ]] || dependency=(--dependency="afterany:$previous")
  job=$(sbatch --parsable ${options[@]+"${options[@]}"} ${dependency[@]+"${dependency[@]}"} --gres="gpu:$type:1" --array="$task_ids%$limit" --cpus-per-task="$TRAIN_CPUS" --mem="$TRAIN_MEMORY" --time="$TRAIN_TIME" --output="$logs/retry_%A_%a.out" --error="$logs/retry_%A_%a.err" "$HERE/train_array.sbatch" "$type")
  job=${job%%;*}; [[ "$job" =~ ^[0-9]+$ ]]
  previous=$job; retry_ids+=("$job")
  printf 'retry_%s=%s\n' "$type" "$job" >> "$logs/submission.txt"
done <<< "$plan"
echo "Monitor retries: squeue -j $(IFS=,; echo "${retry_ids[*]}")"
# The train command reuses intact checkpoints for evaluation; interrupted training restarts.
echo "After completion: python examples/benchmark_yousician_fmkc.py analyze --run_dir '$BENCHMARK_RUN_DIR'"
