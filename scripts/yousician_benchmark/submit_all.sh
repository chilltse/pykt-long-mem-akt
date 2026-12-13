#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
args=(); sizes=(60 120 240); models=(akt akt_fmkc); folds=(0); seeds=(3407); full=0; dry=0
while (($#)); do
  case "$1" in
    --batch-size) args+=(--batch_size "$2"); shift 2;;
    --dry-run) dry=1; shift;;
    --include-full) full=1; args+=(--include_full); shift;;
    --train-student-sizes|--models|--fold|--folds|--seed|--seeds)
      key=$1; shift; values=()
      while (($#)) && [[ "$1" != --* ]]; do values+=("$1"); shift; done
      ((${#values[@]})) || { echo "Missing values for $key" >&2; exit 1; }
      case "$key" in
        --train-student-sizes) sizes=("${values[@]}"); args+=(--train_student_sizes "${values[@]}");;
        --models) models=("${values[@]}"); args+=(--models "${values[@]}");;
        --fold|--folds) folds=("${values[@]}"); args+=(--folds "${values[@]}");;
        --seed|--seeds) seeds=("${values[@]}"); args+=(--seeds "${values[@]}");;
      esac;;
    *) echo "Unknown option: $1" >&2; exit 1;;
  esac
done
[[ -f "$YOUSICIAN_RAW_FILE" ]] || { echo "Dataset missing" >&2; exit 1; }
# Reject duplicate dimensions: prepare would otherwise reuse output directories.
for dimension in sizes models folds seeds; do
  eval 'values=("${'"$dimension"'[@]}")'
  [[ "$(printf '%s\n' "${values[@]}" | sort -u | wc -l | tr -d ' ')" == "${#values[@]}" ]] || { echo "Duplicate $dimension" >&2; exit 1; }
done
for model in "${models[@]}"; do
  [[ "$model" == akt || "$model" == akt_fmkc ]] || { echo "Invalid model: $model" >&2; exit 1; }
done
if ((full)); then
  for size in "${sizes[@]}"; do
    [[ "$size" != full ]] || { echo 'Duplicate full size' >&2; exit 1; }
  done
fi
count=$((  (${#sizes[@]} + full) * ${#models[@]} * ${#folds[@]} * ${#seeds[@]} ))
plan=$(python "$HERE/gpu_plan.py" "$count" "${#models[@]}")
run_id="run_$(date -u +%Y%m%dT%H%M%SZ)_$$"
export BENCHMARK_RUN_DIR="$BENCHMARK_OUTPUT_ROOT/$run_id"
export BENCHMARK_CODE_ROOT="$BENCHMARK_OUTPUT_ROOT/${run_id}_code"
export BENCHMARK_CLUSTER_ENV="$ENV_FILE"
export BENCHMARK_GPU_CHECKER="$BENCHMARK_CODE_ROOT/scripts/yousician_benchmark/check_gpu.py"
logs="$BENCHMARK_OUTPUT_ROOT/${run_id}_logs"
shared=(); [[ -z "${SLURM_ACCOUNT:-}" ]] || shared+=(--account="$SLURM_ACCOUNT")
[[ -z "${SLURM_QOS:-}" ]] || shared+=(--qos="$SLURM_QOS")
cpu=(); gpu=(); [[ -z "${CPU_PARTITION:-}" ]] || cpu+=(--partition="$CPU_PARTITION")
[[ -z "${GPU_PARTITION:-}" ]] || gpu+=(--partition="$GPU_PARTITION")
prepare=(sbatch --parsable ${shared[@]+"${shared[@]}"} ${cpu[@]+"${cpu[@]}"} --cpus-per-task="$PREPARE_CPUS" --mem="$PREPARE_MEMORY" --time="$PREPARE_TIME" --output="$logs/prepare_%j.out" --error="$logs/prepare_%j.err")
train=(sbatch --parsable ${shared[@]+"${shared[@]}"} ${gpu[@]+"${gpu[@]}"} --cpus-per-task="$TRAIN_CPUS" --mem="$TRAIN_MEMORY" --time="$TRAIN_TIME" --output="$logs/train_%A_%a.out" --error="$logs/train_%A_%a.err")
analyze=(sbatch --parsable ${shared[@]+"${shared[@]}"} ${cpu[@]+"${cpu[@]}"} --cpus-per-task="$ANALYZE_CPUS" --mem="$ANALYZE_MEMORY" --time="$ANALYZE_TIME" --output="$logs/analyze_%j.out" --error="$logs/analyze_%j.err")
echo "Run: $BENCHMARK_RUN_DIR; tasks=$count; sizes=${sizes[*]}; full=$full; models=${models[*]}; folds=${folds[*]}; seeds=${seeds[*]}"
echo "Static typed arrays; global cap=$MAX_CONCURRENT_GPU_JOBS; per-array cap=${MAX_CONCURRENT_GPU_JOBS_PER_ARRAY:-8} (also capped by inventory)."
if ((dry)); then
  printf '%q ' "${prepare[@]}" "$HERE/prepare.sbatch" ${args[@]+"${args[@]}"}; echo
  prepare_id=PREPARE_JOB
else
  command -v sbatch >/dev/null
  [[ -z "$(git -C "$PROJECT_ROOT" status --porcelain --untracked-files=no)" ]] || { echo 'Commit tracked changes before submission' >&2; exit 1; }
  mkdir -p "$logs"
  git -C "$PROJECT_ROOT" worktree add --detach "$BENCHMARK_CODE_ROOT" HEAD
  prepare_id=$("${prepare[@]}" "$BENCHMARK_CODE_ROOT/scripts/yousician_benchmark/prepare.sbatch" ${args[@]+"${args[@]}"}); prepare_id=${prepare_id%%;*}
  [[ "$prepare_id" =~ ^[0-9]+$ ]]
  printf '%s\n' "$plan" > "$logs/gpu_plan.tsv"
  printf 'prepare=%s\nrun_dir=%s\ncode_root=%s\n' "$prepare_id" "$BENCHMARK_RUN_DIR" "$BENCHMARK_CODE_ROOT" > "$logs/submission.txt"
fi
train_ids=(); wave_ids=(); previous=""; current_wave=0
while IFS=$'\t' read -r wave type limit ids; do
  if [[ "$wave" != "$current_wave" ]]; then
    previous=$(IFS=:; echo "${wave_ids[*]}")
    wave_ids=(); current_wave=$wave
  fi
  dependency="afterok:$prepare_id"
  [[ -z "$previous" ]] || dependency+=",afterany:$previous"
  command=("${train[@]}" "--gres=gpu:$type:1" "--array=$ids%$limit" "--dependency=$dependency")
  if ((dry)); then
    printf '%q ' "${command[@]}" "$HERE/train_array.sbatch" "$type"; echo
    train_id="TRAIN_${type}"
  else
    train_id=$("${command[@]}" "$BENCHMARK_CODE_ROOT/scripts/yousician_benchmark/train_array.sbatch" "$type"); train_id=${train_id%%;*}
    [[ "$train_id" =~ ^[0-9]+$ ]]
    printf 'train_%s=%s\n' "$type" "$train_id" >> "$logs/submission.txt"
  fi
  train_ids+=("$train_id"); wave_ids+=("$train_id")
done <<< "$plan"
all_train=$(IFS=:; echo "${train_ids[*]}")
if ((dry)); then
  printf '%q ' "${analyze[@]}" "--dependency=afterany:$all_train" "$HERE/analyze.sbatch"; echo
else
  analyze_id=$("${analyze[@]}" "--dependency=afterany:$all_train" "$BENCHMARK_CODE_ROOT/scripts/yousician_benchmark/analyze.sbatch"); analyze_id=${analyze_id%%;*}
  [[ "$analyze_id" =~ ^[0-9]+$ ]]
  all_jobs="$prepare_id,${all_train//:/,},$analyze_id"
  printf 'train=%s\nanalyze=%s\nall_jobs=%s\n' "${all_train//:/,}" "$analyze_id" "$all_jobs" >> "$logs/submission.txt"
  echo "Monitor: squeue -j $all_jobs"
  echo "Accounting: sacct -j $all_jobs --format=JobID,State,ExitCode,Elapsed,AllocTRES"
fi
