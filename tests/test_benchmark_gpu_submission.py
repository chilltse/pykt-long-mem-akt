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


checker = load('check_gpu')


def environment(tmp_path, config='GPU_TYPES="a100 a6000 3090 a30"', cap=19):
    raw = tmp_path / 'raw.json'
    raw.write_text('{}')
    env_file = tmp_path / 'cluster.env'
    env_file.write_text((SCRIPTS / 'cluster.env.example').read_text() + '\n' +
                       f'PROJECT_ROOT={shlex.quote(str(ROOT))}\nYOUSICIAN_RAW_FILE={raw}\n'
                       f'BENCHMARK_OUTPUT_ROOT={tmp_path}/output\n'
                       f'MAX_CONCURRENT_GPU_JOBS={cap}\n' + config + '\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith(('GPU_', 'BENCHMARK_'))}
    env['BENCHMARK_CLUSTER_ENV'] = str(env_file)
    return env


def submit(tmp_path, config, args=(), cap=19, dry=True):
    return subprocess.run(['bash', str(SCRIPTS / 'submit_all.sh'),
                           *(['--dry-run'] if dry else []), *args],
                          env=environment(tmp_path, config, cap), capture_output=True, text=True)


DEFAULT_EXCLUDE = 'gpusrv-3,gpusrv-5,gpusrv-8,gpusrv-10,gpusrv-11,mlcv2'


@pytest.mark.parametrize('args,count', [([], 6), (['--include-full'], 8),
    (['--train-student-sizes', '60', '--models', 'akt'], 1),
    (['--train-student-sizes', '60', '120', '--seeds', '1', '2', '--folds', '0', '1'], 16)])
@pytest.mark.parametrize('cap', [1, 2, 10])
def test_dry_run(tmp_path, args, count, cap):
    result = submit(tmp_path, '', args, cap=cap)
    assert result.returncode == 0, result.stderr
    commands = [shlex.split(line) for line in result.stdout.splitlines() if line.startswith('sbatch ')]
    assert len(commands) == 3
    prepare, train, analyze = commands
    assert prepare[-1].endswith('prepare.sbatch') or any(x.endswith('prepare.sbatch') for x in prepare)
    assert '--gres=gpu:1' in train
    assert f'--array=0-{count - 1}%{cap}' in train
    assert '--exclude=' + DEFAULT_EXCLUDE in train
    assert '--dependency=afterok:PREPARE_JOB' in train
    assert '--dependency=afterany:TRAIN_JOB' in analyze
    assert not any(x.startswith(('--exclude=', '--gres=', '--array=')) for x in prepare + analyze)
    assert not (tmp_path / 'output').exists()


@pytest.mark.parametrize('config,exclude', [
    ('GPU_EXCLUDE_NODES=gpusrv-3', 'gpusrv-3'), ('GPU_EXCLUDE_NODES=""', None),
    ('unset GPU_EXCLUDE_NODES', DEFAULT_EXCLUDE),
    ('GPU_RESOURCE="--gres=gpu:a100:1"\nGPU_TYPE=a100\nMAX_CONCURRENT_GPU_JOBS_PER_ARRAY=8', DEFAULT_EXCLUDE)])
def test_node_config_and_legacy_settings(tmp_path, config, exclude):
    result = submit(tmp_path, config)
    assert result.returncode == 0, result.stderr
    train = next(shlex.split(line) for line in result.stdout.splitlines() if '--array=' in line)
    assert '--gres=gpu:1' in train
    assert [x for x in train if x.startswith('--exclude=')] == ([] if exclude is None else ['--exclude=' + exclude])


@pytest.mark.parametrize('config', ['GPU_TYPES=h100', 'GPU_TYPES="a100 a100"', 'GPU_TYPES=""',
    'MAX_CONCURRENT_GPU_JOBS=0', 'MAX_CONCURRENT_GPU_JOBS=-1', 'MAX_CONCURRENT_GPU_JOBS=abc', 'CONDA_ENV=blackwell'])
def test_invalid(tmp_path, config):
    result = submit(tmp_path, config)
    assert result.returncode != 0
    assert 'sbatch ' not in result.stdout


@pytest.mark.parametrize('gpu,name,cc', [('a100', 'NVIDIA A100-SXM4-80GB', (8, 0)),
    ('a6000', 'NVIDIA RTX A6000', (8, 6)), ('3090', 'NVIDIA GeForce RTX 3090', (8, 6)),
    ('a30', 'NVIDIA A30', (8, 0))])
def test_gpu_check(gpu, name, cc):
    assert checker.validate(name, cc) == gpu
    with pytest.raises(ValueError):
        checker.validate(name, (9, 0))
    with pytest.raises(ValueError):
        checker.validate('NVIDIA RTX PRO 6000 Blackwell', (12, 0))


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
    assert metadata['train'] == '102'
    assert metadata['all_jobs'] == '101,102,103'
    assert metadata['gpu_scheduling'] == 'dynamic'
    assert metadata['gpu_exclude_nodes'] == DEFAULT_EXCLUDE
    root = Path(metadata['run_dir'])
    root.mkdir()
    result = subprocess.run(['python', str(SCRIPTS / 'collect_results.py'), '--run-dir', str(root)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    archive = next((root.parent / 'archives').glob('*.tar.gz'))
    with tarfile.open(archive) as tar:
        assert set(tar.getnames()) == {logs.name + '/submission.txt'}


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
        (logs / 'gpu_plan.tsv').write_text('0\ta100\t2\t0,1\n1\ta30\t1\t2,3,4,5,6,7\n')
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
    assert len(commands) == 1
    cmd = commands[0]
    assert '--gres=gpu:1' in cmd
    assert '--exclude=' + DEFAULT_EXCLUDE in cmd
    assert '--array=1,2,4,5,7%19' in cmd
    assert (logs / 'submission.txt').read_text() == 'retry=1\n'


@pytest.mark.parametrize('name,cc', [('NVIDIA H100', (9, 0)), ('NVIDIA RTX 4090', (8, 9)),
    ('NVIDIA GeForce RTX 3090 Ti', (8, 6)), ('NVIDIA A10', (8, 6)),
    ('NVIDIA A100', (8, 6)), ('NVIDIA RTX A6000', (8, 0))])
def test_reject_other_gpu(name, cc):
    with pytest.raises(ValueError):
        checker.validate(name, cc)


def test_restricted_runtime_whitelist():
    with pytest.raises(ValueError):
        checker.validate('NVIDIA A30', (8, 0), ['a100'])


def test_launcher_rejects_before_training(tmp_path):
    env = environment(tmp_path)
    code = tmp_path / 'code'
    (code / 'examples').mkdir(parents=True)
    marker = tmp_path / 'trained'
    (code / 'examples/benchmark_yousician_fmkc.py').write_text(f'from pathlib import Path\nPath({str(marker)!r}).touch()\n')
    # Fake only CUDA discovery; execute the real checker and Slurm launcher.
    (code / 'torch.py').write_text("""__version__ = '1.13.1'
class version:
    cuda = '11.7'
class cuda:
    @staticmethod
    def is_available(): return True
    @staticmethod
    def device_count(): return 1
    @staticmethod
    def get_device_name(i): return 'NVIDIA H100'
    @staticmethod
    def get_device_capability(i): return (9, 0)
""")
    env.update(BENCHMARK_CODE_ROOT=str(code), BENCHMARK_GPU_CHECKER=str(SCRIPTS / 'check_gpu.py'),
               BENCHMARK_RUN_DIR=str(tmp_path / 'run'), SLURM_ARRAY_TASK_ID='0', PYTHONPATH=str(code))
    result = subprocess.run(['bash', str(SCRIPTS / 'train_array.sbatch')], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'Unsupported GPU' in result.stderr
    assert not marker.exists()
    (code / 'torch.py').write_text((code / 'torch.py').read_text().replace('NVIDIA H100', 'NVIDIA A100-SXM4-80GB').replace('(9, 0)', '(8, 0)'))
    result = subprocess.run(['bash', str(SCRIPTS / 'train_array.sbatch')], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert marker.exists()
