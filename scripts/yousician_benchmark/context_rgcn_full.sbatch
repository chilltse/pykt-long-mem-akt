#!/usr/bin/env bash
#SBATCH --job-name=rgcn_full
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=rgcn_full_%j.out
#SBATCH --mail-user=Nanxuan.Xie@anu.edu.au
#SBATCH --mail-type=END,FAIL,TIME_LIMIT

set -euo pipefail

seed="${1:?seed required}"
shift

root="$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)"
cd "$root/examples"

all_models=()

for base in rgcn_6 rgcn_9 rgcn_3_pre rgcn_3_pre_next rgcn_3_cur rgcn_3_next; do
    all_models+=("$base" "${base}_noid" "${base}_noid_nodrift")
done

# 如果没有指定模型，则运行全部18个模型
if (( $# == 0 )); then
    set -- "${all_models[@]}"
fi

if [[ "${CONDA_DEFAULT_ENV:-}" != pykt ]]; then
    conda_sh="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
    source "$conda_sh"
    conda activate pykt
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

fold="${FOLD:-0}"

echo "commit=$(git rev-parse HEAD)"
echo "seed=$seed fold=$fold"
echo "models=$*"

nvidia-smi

for model in "$@"; do

    if [[ " ${all_models[*]} " != *" $model "* ]]; then
        echo "Invalid model: $model" >&2
        exit 2
    fi

    out="results/context_rgcn_full/fold${fold}/seed${seed}/job${SLURM_JOB_ID}/${model}"

    echo "========================================"
    echo "Starting model=$model seed=$seed"
    echo "Output=$out"
    echo "Time=$(date)"
    echo "========================================"

    python -u compare_context_rgcn_noid.py \
        --dataset_name yousician_context \
        --fold "$fold" \
        --seed "$seed" \
        --subset_seed 1024 \
        --train_students 480 \
        --valid_students 80 \
        --test_students 80 \
        --models "$model" \
        --drift response \
        --num_epochs "${MAX_EPOCHS:-40}" \
        --batch_size 8 \
        --block_size 128 \
        --cache_blocks 1 \
        --seq_len 128 \
        --d_model 256 \
        --d_ff 512 \
        --n_blocks 4 \
        --num_attn_heads 8 \
        --field_dim "${FIELD_DIM:-32}" \
        --rgcn_hidden "${RGCN_HIDDEN:-32}" \
        --learning_rate 0.0001 \
        --dropout 0.2 \
        --l2 0.00001 \
        --log_every 100 \
        --output_dir "$out" \
        --require_cuda

    echo "Completed model=$model at $(date)"

done

echo "All requested models completed at $(date)"
