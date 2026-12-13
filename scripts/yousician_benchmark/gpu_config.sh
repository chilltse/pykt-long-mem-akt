# Shared submission policy. Source after common.sh; does not submit jobs.
: "${CONDA_ENV:=pykt}"
[[ "$CONDA_ENV" == pykt ]] || { echo 'Expected Conda environment pykt' >&2; exit 1; }
export GPU_TYPES=${GPU_TYPES-'a100 a6000 3090 a30'}
export GPU_EXCLUDE_NODES=${GPU_EXCLUDE_NODES-'gpusrv-3,gpusrv-5,gpusrv-8,gpusrv-10,gpusrv-11,mlcv2'}
export MAX_CONCURRENT_GPU_JOBS=${MAX_CONCURRENT_GPU_JOBS:-2}
[[ "$MAX_CONCURRENT_GPU_JOBS" =~ ^[1-9][0-9]*$ ]] || { echo 'MAX_CONCURRENT_GPU_JOBS must be a positive integer' >&2; exit 1; }
if [[ -n "${GPU_RESOURCE:-}${GPU_TYPE:-}${MAX_CONCURRENT_GPU_JOBS_PER_ARRAY:-}" ]]; then
  echo 'Legacy GPU_RESOURCE/GPU_TYPE/per-array settings are ignored: using one dynamic --gres=gpu:1 array.' >&2
fi
read -r -a allowed_types <<< "$GPU_TYPES"
python "$HERE/check_gpu.py" --validate-config --allowed "${allowed_types[@]}"
