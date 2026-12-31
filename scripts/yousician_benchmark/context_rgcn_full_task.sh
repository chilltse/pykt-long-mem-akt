#!/usr/bin/env bash
# Called from the two seed-specific Slurm arrays. One GPU, one model, one seed.
set -euo pipefail
seed="${1:?seed required}"
task="${SLURM_ARRAY_TASK_ID:?submit a Slurm array}"
root="$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)"
cd "$root/examples"

# Keep ordering stable; pair each identity/difficulty ablation.
models=()
for base in rgcn_6 rgcn_9 rgcn_3_pre rgcn_3_pre_next rgcn_3_cur rgcn_3_next; do
    models+=("$base" "${base}_noid" "${base}_noid_nodrift")
done
[[ "$task" =~ ^[0-9]+$ ]] && (( task < ${#models[@]} )) || { echo "Invalid array task: $task" >&2; exit 2; }
model="${models[$task]}"

if [[ "${CONDA_DEFAULT_ENV:-}" != pykt ]]; then
    conda_sh="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
    source "$conda_sh"
    conda activate pykt
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
fold="${FOLD:-0}"
out="results/context_rgcn_full/fold${fold}/seed${seed}/job${SLURM_ARRAY_JOB_ID}/${model}"
echo "commit=$(git rev-parse HEAD) seed=$seed fold=$fold task=$task model=$model output=$out"
nvidia-smi
python -u compare_context_rgcn_noid.py \
    --dataset_name yousician_context \
    --fold "$fold" --seed "$seed" --subset_seed 1024 \
    --train_students 480 --valid_students 80 --test_students 80 \
    --models "$model" --drift response \
    --num_epochs "${MAX_EPOCHS:-200}" --batch_size 8 \
    --block_size 128 --cache_blocks 1 --seq_len 128 \
    --d_model 256 --d_ff 512 --n_blocks 4 --num_attn_heads 8 \
    --field_dim 32 --rgcn_hidden 32 --learning_rate 0.0001 \
    --dropout 0.2 --l2 0.00001 --log_every 100 \
    --output_dir "$out" --require_cuda
