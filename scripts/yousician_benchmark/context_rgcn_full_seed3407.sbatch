#!/usr/bin/env bash
#SBATCH --job-name=rgcn_full_3407
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-17%2
#SBATCH --output=rgcn_full_3407_%A_%a.out
set -euo pipefail
root="$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)"
exec bash "$root/scripts/yousician_benchmark/context_rgcn_full_task.sh" 3407
