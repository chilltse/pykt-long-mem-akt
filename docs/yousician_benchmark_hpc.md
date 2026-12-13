# Yousician benchmark：开发与 HPC 使用

本框架在本地开发，HPC 独立运行，不需要 Codex、LLM 或网络 API。入口为
`examples/benchmark_yousician_fmkc.py`，支持 `prepare/train/evaluate/analyze/summarize/status/smoke`。

## 本地验收

```bash
conda activate pykt
bash scripts/yousician_benchmark/run_local.sh
```

执行依赖检查、回归测试、两规模 × 两模型的 CPU 合成训练、checkpoint 重载、独立 evaluate、
CPU analyze、事件身份完整性检查、Slurm 命令 dry-run、Shell 语法检查及归档。
仅合成数据参与训练；输出在临时目录，命令结束时打印实际路径。

## 正式数据 prepare（不训练）

```bash
python examples/benchmark_yousician_fmkc.py prepare \
  --raw_file data/yousician_full/yousician_ukulele.json \
  --run_dir saved_model/yousician_fmkc_benchmark/run_manual \
  --train_student_sizes 60 120 240 --include_full
```

目录必须不存在，避免覆盖结果。数据不上传 Git。默认固定 test=20%，剩余学生按现有
5-fold 规则取 fold 0 验证集；train pool 用 `random.Random(1024).shuffle` 排列后取嵌套前缀。
每规模独立 fit encoding，验证/测试完全固定。训练池不足请求人数直接报错。
canonical events 按学生存储一份，任务只编码自己 train/valid/test 学生。
Prepare 仍会在内存读取完整原始 JSON；应配置足够 CPU 内存。

## 提交前

检查变更，只提交代码和测试，不提交原始数据、模型或私人 cluster.env：

```bash
git switch -c feature/yousician-fmkc-benchmark
git add .gitignore pykt/benchmark pykt/datasets/student_block_dataset.py \
  pykt/models/train_model.py pykt/preprocess/yousician_field_preprocess.py \
  examples/benchmark_yousician_fmkc.py scripts/yousician_benchmark \
  tests/test_benchmark_prepare.py tests/test_benchmark_metrics.py tests/test_benchmark_export.py \
  docs/yousician_benchmark_hpc.md
git diff --cached --stat
git commit -m "Add staged Yousician AKT FMKC benchmark and Slurm workflow"
git push -u origin feature/yousician-fmkc-benchmark
```

这里仅提供命令，不自动 commit/push。不要把用户的原始 JSON fixture 加入提交。

## HPC 配置与提交

```bash
git fetch origin
git switch feature/akt_aktfm_experiment
git pull --ff-only
cp scripts/yousician_benchmark/cluster.env.example scripts/yousician_benchmark/cluster.env
```

编辑 PROJECT_ROOT、CONDA_SH、CONDA_ENV、YOUSICIAN_RAW_FILE、BENCHMARK_OUTPUT_ROOT、
account、partition、QoS、资源参数。示例资源值未在你的集群验证。
使用现有 `CONDA_ENV="pykt"`（PyTorch 1.13.1 + CUDA 11.7），不自动切换环境。
默认配置：

```ini
GPU_TYPES="a100 a6000 3090 a30"
GPU_EXCLUDE_NODES="gpusrv-3,gpusrv-5,gpusrv-8,gpusrv-10,gpusrv-11,mlcv2"
MAX_CONCURRENT_GPU_JOBS=2
```

所有训练任务统一请求 `--gres=gpu:1`，GPU 由 Slurm **动态分配**，不预先绑定任务与型号。
当前按集群信息可使用 gpusrv-6、gpusrv-7、gpusrv-9，共 8 张 A100 和 2 张 RTX 3090。
`GPU_EXCLUDE_NODES` 仅用于训练和 retry 的 `--exclude`；未配置时使用上述默认值，
显式设为空字符串则不添加 `--exclude`。排除列表不是固定的允许节点列表；
新增节点仍可能被 Slurm 分配，因此集群硬件变化时需更新配置。
`GPU_TYPES` 是运行时白名单，不是 Slurm 型号约束。若分配到白名单外 GPU，任务会在
模型初始化前报错退出，不自动重新排队或切换环境。配置文件是可信 shell 文件。
旧的 `GPU_RESOURCE`、`GPU_TYPE`、`MAX_CONCURRENT_GPU_JOBS_PER_ARRAY` 设置会打印
提示后忽略；请从配置中删除。静态调度模式已移除。

```bash
bash scripts/yousician_benchmark/submit_all.sh \
  --train-student-sizes 60 120 240 --include-full --fold 0 --seed 3407 --dry-run
bash scripts/yousician_benchmark/submit_all.sh \
  --train-student-sizes 60 120 240 --include-full --fold 0 --seed 3407
```

支持 `--models akt`、`--folds 0 1`、`--seeds 42 3407`。
提交创建独立 detached worktree，任务启动校验代码 fingerprint；不要修改该目录。
Prepare CPU → afterok 单个 Train Array → afterany 单个 Analyze CPU。
GPU 任务要求 CUDA 可用，绝不静默回退 CPU；不在 Job 内 git pull 或升级依赖。
日志和 submission.txt 位于相邻 `<run_id>_logs`，源码位于 `<run_id>_code`。

## 独立运行与恢复

```bash
python examples/benchmark_yousician_fmkc.py train --run_dir RUN --task_id 0 --require_cuda
python examples/benchmark_yousician_fmkc.py evaluate --run_dir RUN --task_id 0
python examples/benchmark_yousician_fmkc.py analyze --run_dir RUN --bootstrap_replicates 2000
python examples/benchmark_yousician_fmkc.py summarize --run_dir RUN
python examples/benchmark_yousician_fmkc.py status --run_dir RUN
bash scripts/yousician_benchmark/retry_failed.sh --run-dir RUN
```

任务以 task_manifest.json 查询参数，不靠模型/规模硬编码数组。完整任务通过产物 SHA-256 验证后跳过。
完成训练且 checkpoint 存在时仅重做 evaluate；中断训练从头开始，旧失败文件移入 attempts。
没有 optimizer resume。重试后重新执行 analyze。状态 running 但产物不完整的任务属于未完成，
需结合 squeue 确认已停止后再重试，避免并发重复执行同一 task。

## 归档

```bash
bash scripts/yousician_benchmark/collect_results.sh --run-dir RUN --mode summary
```

默认排除 canonical 数据、checkpoint、预测和日志；可增加 `--include-checkpoints`、
`--include-predictions`、`--include-logs` 或 `--mode full`。full 也不含 raw/canonical 数据。
输出唯一 tar.gz、SHA-256、文件清单。使用实际集群地址替换打印的 `<host>` 后下载。

## 科学解释与当前边界

保持原模型和训练行为：Adam weight_decay=0，PID 正则 l2=1e-5，梯度裁剪 5，
validation AUC 提升阈值 .001，patience=10。预测用最佳 checkpoint，真实历史 response。
普通 AKT 的 reset 按参数第一维等于 n_pid+1 清零；dense q embedding 也可能被清零。
本实验保留该行为并导出真实初始化，不将架构差异解释为单变量 embedding 消融。

事件输出目前使用流式 jsonl.gz；不强制安装 PyArrow。分析会将单个模型完整预测加载内存，
bootstrap 使用学生 multiplicity 权重，不复制重采样事件；精确 AUC 预排序并正确处理相同分数，千万级数据
的 2000 次 bootstrap 可能较慢且需要较大内存。可显式修改 replicate 数并在结果中记录，不能称作
已验证大规模性能。当前没有实现可选 dataset_prefix 模式。

报告不伪造缺失结果。固定模型 bootstrap CI 不代表训练随机性；不同规模 epoch 数相同并不等于
优化步骤/计算预算相同。宏学生 AUC 排除单类学生；概率指标和 reliability 数据包含于 metrics JSON。

已验证：本地 CPU 合成流程、模型回归、Shell 语法、Slurm dry-run。
未验证：真实 CUDA、真实 sbatch 提交、集群资源容量、千万级训练和分析性能。

## 本次实际验收记录（2026-11-14）

- `run_local.sh`：115 passed、1 skipped；四个 synthetic 任务全部完成；独立 evaluate/analyze、
  导出事件检查、Shell syntax、Slurm dry-run、summary archive 均成功。
- 合成产物目录：`/private/var/folders/kz/wk9mldfj64s3c0wh336bpm_w0000gn/T/yousician-local.5KTlrJ/synthetic`。
  这是本地临时目录，不是 HPC 配置；重跑会打印新目录。
- 真实子集 `data/yousician/yousician_ukulele.json`：10,387 条原始记录，26 名有效学生，
  307,659 个有效事件，1,106 个 KC；1,055 个排序键重复组，沿用原始输入顺序 tie-break。
- 真实子集 prepare 验证规模为 2、4、full（16）名训练学生；验证/测试均为 5 名学生，
  分别固定为 81,951 / 57,816 个事件。
- 三规模训练事件分别 11,844 / 24,170 / 167,892；question vocab 分别 127 / 423 / 861。
  此子集不够 60 人，不能把它当作正式 60/120/240 数据效率实验。
- 真实子集产物：`/private/tmp/yousician-subset-prepare-1794649469`，仅 prepare，没有训练。
- 570 MB 完整原始文件的本地 prepare 未完成并主动终止；完整数据验证需在 HPC 执行。
- 没有正式模型实验，没有 CUDA/Slurm 实测，没有 commit/push。

## 动态 GPU 调度与监控

所有 manifest task ID 放入同一个 `--array=0-(N-1)%MAX_CONCURRENT_GPU_JOBS`，不重编号、
不按 GPU 类型分组，不做加权轮询或分波。`MAX_CONCURRENT_GPU_JOBS` 直接控制此数组
同时运行的任务数；它不是跨多次提交的全局上限，也不预先按 GPU 库存截断。
AKT 与 AKT-FMKC 不保证被分配到同一种 GPU，实际型号记录在任务日志中。
`run_optimized_hpc.sh` 使用同一调度入口，保留该 wrapper 原有的 batch-size 行为。
本次调度修改不改变任何模型、训练参数、Loss 或数据处理。

Prepare 只运行一次；Train Array 依赖 `afterok:PREPARE_JOB`；Analyze 只运行一次，
依赖 `afterany:TRAIN_JOB`，等待整个训练数组终止（包括失败任务）。若 Prepare 失败，
Train 不会启动，无法满足的依赖如何清理由集群策略决定。

运行时检查要求恰好一个可见 CUDA GPU，且型号及 compute capability 均匹配：
A100/A30 为 sm_80，RTX A6000/RTX 3090 为 sm_86。其他型号即使属于 Ampere 也拒绝。
检查先于训练 Python 入口执行；GPU 型号、capability、torch/CUDA 版本写入 Slurm 日志。

```bash
# 编辑 cluster.env 后预览；不会创建作业、结果或 worktree。
bash scripts/yousician_benchmark/submit_all.sh --include-full --dry-run
# 准备好后手动提交；仍要求 tracked 文件无未提交修改。
bash scripts/yousician_benchmark/submit_all.sh --include-full
# 多个训练规模、seed、fold：
bash scripts/yousician_benchmark/submit_all.sh \
  --train-student-sizes 60 120 240 --seeds 42 3407 --folds 0 1 --dry-run

RUN=/absolute/path/to/run_YYYYMMDDTHHMMSSZ_PID
# 包含三阶段和全部 retry；同时兼容历史静态数组的元数据。
JOBS=$(awk -F= '/^(prepare|train|analyze|retry|retry_[^=]+)=/ {print $2}' "${RUN}_logs/submission.txt" | paste -sd, -)
squeue -j "$JOBS"
sacct -j "$JOBS" --format=JobID,State,ExitCode,Elapsed,AllocTRES
python examples/benchmark_yousician_fmkc.py status --run_dir "$RUN"
bash scripts/yousician_benchmark/collect_results.sh --run-dir "$RUN" --include-logs
# 原始作业终止后再恢复：
bash scripts/yousician_benchmark/retry_failed.sh --run-dir "$RUN"
# retry 结束后，按原有恢复流程手动重新分析：
python examples/benchmark_yousician_fmkc.py analyze --run_dir "$RUN"
```

`submission.txt` 逐步记录 prepare/train/analyze ID、all_jobs、动态调度方式、节点排除
列表、GPU 白名单和并发数；部分提交失败时已返回的 job ID 仍可查看。结果归档仍包含
submission 元数据；`--include-logs` 收集相邻的 Slurm 日志。历史 `gpu_plan.tsv` 如存在
仍可归档，但新提交不创建它，retry 也不读取静态分配。

Retry 从原 manifest 中提取尚未完成的全局 task ID，提交一个稀疏 Train Array，
使用相同 `--gres=gpu:1`、当前节点排除设置、白名单和并发上限，追加 `retry=JOB_ID`。
保留原始 immutable model checkout、代码身份验证、数据指纹、checkpoint 和恢复行为；
旧静态实验也可通过当前 launcher 动态重试，无需修改旧结果或快照。
不要在原任务仍运行时重试。每次新实验仍使用新目录和独立 detached worktree。

本地验证命令：

```bash
python -m pytest -q tests/test_benchmark_gpu_submission.py
```

测试使用 dry-run 和模拟 sbatch/git/CUDA discovery，不提交集群作业。
实际 Slurm 节点可用性与 CUDA 硬件执行需在集群验证，本地不报告 GPU 性能结论。

本次本地验证结果：**39 passed**，覆盖全部 benchmark shell/Slurm 脚本语法、三阶段
单数组 dry-run、任务范围与并发、默认/自定义/空节点排除、无效配置、旧配置提示、
模拟提交元数据与归档、旧/新实验 retry，以及 GPU 型号/capability 拒绝和启动顺序。
未运行真实 Slurm/CUDA 硬件测试，未提交实验。
