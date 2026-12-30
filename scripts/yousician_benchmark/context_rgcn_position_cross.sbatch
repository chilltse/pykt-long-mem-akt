#!/usr/bin/env bash
#SBATCH --job-name=rgcn_pos_cross
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-5%2
#SBATCH --output=rgcn_pos_cross_%A_%a.out
set -euo pipefail
: "${JOB3407:?Set JOB3407 to the training array ID}"
: "${JOB42:?Set JOB42 to the training array ID}"
root="$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)"
cd "$root/examples"
if [[ "${CONDA_DEFAULT_ENV:-}" != pykt ]]; then
    source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
    conda activate pykt
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
models=(rgcn_3_pre_next_noid rgcn_3_pre_next rgcn_3_pre)
seeds=(3407 42)
jobs=("$JOB3407" "$JOB42")
i="${SLURM_ARRAY_TASK_ID:?}"
[[ "$i" =~ ^[0-9]+$ ]] && (( i < 6 )) || exit 2
seed="${seeds[i/3]}"
job="${jobs[i/3]}"
model="${models[i%3]}"
fold="${FOLD:-0}"
run="$root/examples/results/context_rgcn_full/fold${fold}/seed${seed}/job${job}/${model}"
out="$root/examples/results/context_rgcn_position_cross/fold${fold}/seed${seed}/job${SLURM_ARRAY_JOB_ID}/${model}"
# A best checkpoint by itself is not a completed training run. Require metrics.
for file in "$run/protocol.json" "$run/$model/qid_model.ckpt" "$run/$model/metrics.json"; do
    [[ -f "$file" ]] || { echo "Missing completed training artifact: $file" >&2; exit 2; }
done
python - "$run" "$model" <<'PY'
import json, sys
from pathlib import Path
run, model = Path(sys.argv[1]), sys.argv[2]
p = json.loads((run/model/"model_params.json").read_text())
assert p["drift"] == "response", "Expected AKT-style scalar response drift"
assert p["use_question_id"] == (not model.endswith("_noid")), "Unexpected question ID setting"
PY
python -u compare_part_position_decay.py \
    --checkpoint_run "$run" --model "$model" \
    --raw_file "${RAW_FILE:-$root/data/yousician_full/yousician_ukulele.json}" \
    --output_dir "$out" --require_cuda
