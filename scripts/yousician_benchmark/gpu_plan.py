"""Static Ampere array allocation; no torch or Slurm dependency."""
import argparse
import os
import re

CAPACITY = {'a100': 8, 'a6000': 4, '3090': 6, 'a30': 1}


def configuration(env):
    types = env.get('GPU_TYPES', '').split()
    resource = env.get('GPU_RESOURCE', '')
    if resource:
        match = re.fullmatch(r'--gres=gpu:(a100|a6000|3090|a30):1', resource)
        if not match:
            # Legacy generic requests are safe only with an explicit supported type.
            if resource in ('--gres=gpu:1', '--gpus=1') and env.get('GPU_TYPE') in CAPACITY:
                legacy = env['GPU_TYPE']
            else:
                raise ValueError('GPU_RESOURCE requires --gres=gpu:SUPPORTED_TYPE:1 (or generic resource plus GPU_TYPE)')
        else:
            legacy = match[1]
        if types and types != [legacy]:
            raise ValueError('GPU_TYPES conflicts with GPU_RESOURCE; unset GPU_RESOURCE for multiple types')
        types = [legacy]
    if not types:
        types = list(CAPACITY)
    if len(set(types)) != len(types) or any(t not in CAPACITY for t in types):
        raise ValueError('GPU_TYPES must contain unique types from a100 a6000 3090 a30')
    if env.get('CONDA_ENV', 'pykt') != 'pykt':
        raise ValueError('This benchmark requires the existing pykt Conda environment')
    global_limit = int(env.get('MAX_CONCURRENT_GPU_JOBS', '2'))
    per_array = int(env.get('MAX_CONCURRENT_GPU_JOBS_PER_ARRAY', '8'))
    if min(global_limit, per_array) < 1:
        raise ValueError('Concurrency limits must be positive integers')
    return types, global_limit, per_array


def plan(count, width, env):
    types, global_limit, per_array = configuration(env)
    if count < 1 or width not in (1, 2) or count % width:
        raise ValueError('Invalid task count or model group width')
    # Weighted cycle follows the available inventory, keeping pairs together.
    cycle = [t for i in range(max(CAPACITY.values())) for t in types if i < CAPACITY[t]]
    assignments = {t: [] for t in types}
    for start in range(0, count, width):
        assignments[cycle[(start // width) % len(cycle)]].extend(range(start, start + width))
    active = [t for t in types if assignments[t]]
    rows = []
    for offset in range(0, len(active), global_limit):
        wave = active[offset:offset + global_limit]
        for i, t in enumerate(wave):
            quota = global_limit // len(wave) + (i < global_limit % len(wave))
            limit = min(CAPACITY[t], per_array, quota, len(assignments[t]))
            rows.append((offset // global_limit, t, limit, ','.join(map(str, assignments[t]))))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('count', type=int)
    parser.add_argument('width', type=int)
    args = parser.parse_args()
    try:
        for row in plan(args.count, args.width, os.environ):
            print('\t'.join(map(str, row)))
    except ValueError as exc:
        parser.error(str(exc))
