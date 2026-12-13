#!/usr/bin/env bash
set -euo pipefail
source "$BENCHMARK_CLUSTER_ENV"
: "${CONDA_ENV:=pykt}"
[[ "$CONDA_ENV" == pykt ]] || { echo "Expected Conda environment pykt" >&2; exit 1; }
if [[ -n "${CONDA_SH:-}" ]]; then source "$CONDA_SH"; conda activate "$CONDA_ENV"; fi
GPU_CHECKER="${BENCHMARK_GPU_CHECKER:-$BENCHMARK_CODE_ROOT/scripts/yousician_benchmark/check_gpu.py}"
cd "$BENCHMARK_CODE_ROOT"
export OMP_NUM_THREADS=${TRAIN_CPUS:-4}
read -r -a allowed_types <<< "${GPU_TYPES-a100 a6000 3090 a30}"
python "$GPU_CHECKER" --allowed "${allowed_types[@]}"
python examples/benchmark_yousician_fmkc.py train --run_dir "$BENCHMARK_RUN_DIR" --task_id "$SLURM_ARRAY_TASK_ID" --require_cuda
