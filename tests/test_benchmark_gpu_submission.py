"""Scheduler validation without CUDA, data preparation, or real Slurm calls."""
import importlib.util
import os
from pathlib import Path
import shlex
import subprocess
import tarfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts/yousician_benchmark'


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


planner = load('gpu_plan')
checker = load('check_gpu')


def environment(tmp_path, config='GPU_TYPES="a100 a6000 3090 a30"', cap=19):
    raw = tmp_path / 'raw.json'
    raw.write_text('{}')
    env_file = tmp_path / 'cluster.env'
    env_file.write_text((SCRIPTS / 'cluster.env.example').read_text() + '\n' +
                       f'PROJECT_ROOT={shlex.quote(str(ROOT))}\nYOUSICIAN_RAW_FILE={raw}\n'
                       f'BENCHMARK_OUTPUT_ROOT={tmp_path}/output\nGPU_TYPES=""\n'
                       f'MAX_CONCURRENT_GPU_JOBS={cap}\n' + config + '\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith(('GPU_', 'BENCHMARK_'))}
    env['BENCHMARK_CLUSTER_ENV'] = str(env_file)
    return env


def submit(tmp_path, config, args=(), cap=19, dry=True):
    return subprocess.run(['bash', str(SCRIPTS / 'submit_all.sh'),
                           *(['--dry-run'] if dry else []), *args],
                          env=environment(tmp_path, config, cap), capture_output=True, text=True)


@pytest.mark.parametrize('config,args,count,width,types', [
    ('GPU_TYPES=a100', [], 6, 2, {'a100'}),
    ('GPU_TYPES="a100 a6000 3090 a30"', ['--include-full'], 8, 2, set(planner.CAPACITY)),
    ('GPU_TYPES="a100 a6000 3090 a30"', ['--train-student-sizes', '60', '--models', 'akt'], 1, 1, {'a100'}),
    ('GPU_TYPES="a100 a6000 3090 a30"', ['--train-student-sizes', '60', '120', '--seeds', '1', '2', '--folds', '0', '1'], 16, 2, set(planner.CAPACITY)),
    ('GPU_RESOURCE="--gres=gpu:a6000:1"', [], 6, 2, {'a6000'}),
    ('GPU_RESOURCE="--gres=gpu:1"\nGPU_TYPE=3090', [], 6, 2, {'3090'}),
])
def test_dry_run(tmp_path, config, args, count, width, types):
    result = submit(tmp_path, config, args)
    assert result.returncode == 0, result.stderr
    commands = [shlex.split(line) for line in result.stdout.splitlines() if line.startswith('sbatch ')]
    assert sum(any('prepare.sbatch' in x for x in cmd) for cmd in commands) == 1
    assert sum(any('analyze.sbatch' in x for x in cmd) for cmd in commands) == 1
    assignments = {}
    for cmd in commands[1:-1]:
        gpu = next(x for x in cmd if x.startswith('--gres=')).split(':')[1]
        ids = next(x for x in cmd if x.startswith('--array=')).split('=')[1].split('%')[0]
        assert '--dependency=afterok:PREPARE_JOB' in cmd
        for task in map(int, ids.split(',')):
            assert task not in assignments
            assignments[task] = gpu
    assert set(assignments) == set(range(count))
    assert set(assignments.values()) == types
    if width == 2:
        assert all(assignments[i] == assignments[i + 1] for i in range(0, count, 2))
    dependency = next(x for x in commands[-1] if x.startswith('--dependency='))
    assert set(dependency.split(':')[1:]) == {'TRAIN_' + t for t in types}
    assert not (tmp_path / 'output').exists()


@pytest.mark.parametrize('cap', [1, 2, 3, 4, 8, 19, 30])
def test_global_limit_and_inventory(cap):
    rows = planner.plan(76, 2, {'MAX_CONCURRENT_GPU_JOBS': str(cap)})
    for wave in {r[0] for r in rows}:
        assert sum(r[2] for r in rows if r[0] == wave) <= cap
    for _, gpu, limit, _ in rows:
        assert limit <= planner.CAPACITY[gpu]
    ids = [int(i) for row in rows for i in row[3].split(',')]
    assert sorted(ids) == list(range(76))


def test_wave_dependencies(tmp_path):
    result = submit(tmp_path, 'GPU_TYPES="a100 a6000 3090 a30"', ['--include-full'], cap=2)
    assert result.returncode == 0, result.stderr
    commands = [shlex.split(line) for line in result.stdout.splitlines() if line.startswith('sbatch ')]
    assert sum('--dependency=afterok:PREPARE_JOB,afterany:TRAIN_a100:TRAIN_a6000' in cmd for cmd in commands) == 2
    assert '--dependency=afterany:TRAIN_a100:TRAIN_a6000:TRAIN_3090:TRAIN_a30' in result.stdout


@pytest.mark.parametrize('config', ['GPU_TYPES=h100', 'GPU_TYPES="a100 a100"',
    'GPU_RESOURCE="--gres=gpu:1"', 'GPU_RESOURCE="--gpus=1"',
    'GPU_RESOURCE="--gres=gpu:a100:2"', 'GPU_TYPES=a30\nGPU_RESOURCE="--gres=gpu:a100:1"',
    'MAX_CONCURRENT_GPU_JOBS=0', 'MAX_CONCURRENT_GPU_JOBS_PER_ARRAY=-1', 'CONDA_ENV=blackwell'])
def test_invalid(tmp_path, config):
    result = submit(tmp_path, config)
    assert result.returncode != 0
    assert 'sbatch ' not in result.stdout


@pytest.mark.parametrize('gpu,name,cc', [('a100', 'NVIDIA A100-SXM4-80GB', (8, 0)),
    ('a6000', 'NVIDIA RTX A6000', (8, 6)), ('3090', 'NVIDIA GeForce RTX 3090', (8, 6)),
    ('a30', 'NVIDIA A30', (8, 0))])
def test_gpu_check(gpu, name, cc):
    checker.validate(name, cc, gpu)
    with pytest.raises(ValueError):
        checker.validate(name, (9, 0), gpu)
    with pytest.raises(ValueError):
        checker.validate('NVIDIA RTX PRO 6000 Blackwell', (12, 0), gpu)


def test_submission_metadata_and_collection(tmp_path):
    env = environment(tmp_path)
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    # Only simulate command output; never create a worktree or call a scheduler.
    (bin_dir / 'git').write_text('#!/bin/sh\nexit 0\n')
    counter = tmp_path / 'counter'
    counter.write_text('100')
    (bin_dir / 'sbatch').write_text(f'#!/bin/sh\nn=$(cat {counter})\nn=$((n+1))\necho "$n" > {counter}\necho "$n;cluster"\n')
    for script in bin_dir.iterdir():
        script.chmod(0o755)
    env['PATH'] = str(bin_dir) + os.pathsep + env['PATH']
    result = subprocess.run(['bash', str(SCRIPTS / 'submit_all.sh'), '--include-full'], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    logs = next((tmp_path / 'output').glob('*_logs'))
    metadata = dict(line.split('=', 1) for line in (logs / 'submission.txt').read_text().splitlines())
    assert metadata['train'] == '102,103,104,105'
    assert metadata['all_jobs'] == '101,102,103,104,105,106'
    root = Path(metadata['run_dir'])
    root.mkdir()
    result = subprocess.run(['python', str(SCRIPTS / 'collect_results.py'), '--run-dir', str(root)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    archive = next((root.parent / 'archives').glob('*.tar.gz'))
    with tarfile.open(archive) as tar:
        assert set(tar.getnames()) == {logs.name + '/submission.txt', logs.name + '/gpu_plan.tsv'}


def test_shell_syntax():
    for script in list(SCRIPTS.glob('*.sh')) + list(SCRIPTS.glob('*.sbatch')):
        subprocess.run(['bash', '-n', str(script)], check=True)


@pytest.mark.parametrize('legacy', [False, True])
def test_recovery_keeps_global_ids(tmp_path, legacy):
    import json
    env = environment(tmp_path)
    root = tmp_path / 'run'
    root.mkdir()
    code = Path(str(root) + '_code')
    runtime = code / 'pykt/benchmark'
    runtime.mkdir(parents=True)
    (code / 'pykt/__init__.py').write_text('')
    (runtime / '__init__.py').write_text('')
    (runtime / 'runtime.py').write_text('import json\ndef read(p): return json.loads(p.read_text())\ndef complete(t): return t["done"]\n')
    tasks = [dict(task_id=i, model_name=['akt', 'akt_fmkc'][i % 2], done=i in (0, 3, 6)) for i in range(8)]
    (root / 'task_manifest.json').write_text(json.dumps(tasks))
    logs = Path(str(root) + '_logs')
    logs.mkdir()
    if not legacy:
        (logs / 'gpu_plan.tsv').write_text('\n'.join('\t'.join(map(str, r)) for r in planner.plan(8, 2, {})))
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    calls = tmp_path / 'calls'
    script = bin_dir / 'sbatch'
    script.write_text(f'#!/bin/sh\necho "$*" >> {calls}\nwc -l < {calls} | tr -d " "\n')
    script.chmod(0o755)
    env['PATH'] = str(bin_dir) + os.pathsep + env['PATH']
    result = subprocess.run(['bash', str(SCRIPTS / 'retry_failed.sh'), '--run-dir', str(root)], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    commands = [shlex.split(line) for line in calls.read_text().splitlines()]
    ids = []
    for i, cmd in enumerate(commands):
        assert '--gres=gpu:' + list(planner.CAPACITY)[i] + ':1' in cmd
        if i:
            assert '--dependency=afterany:' + str(i) in cmd
        ids.extend(map(int, next(x for x in cmd if x.startswith('--array=')).split('=')[1].split('%')[0].split(',')))
    assert sorted(ids) == [1, 2, 4, 5, 7]
    assert len((logs / 'submission.txt').read_text().splitlines()) == 4
