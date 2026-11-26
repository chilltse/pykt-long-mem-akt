# Codex Task — 优化 Yousician AKT / AKT-FMKC 训练性能

## 0. 任务目标与执行约束

仓库：`https://github.com/chilltse/pykt-long-mem-akt.git`  
目标分支：`feature/akt_aktfm_experiment`  
已审查的基准 commit：`edd691274591e08dbc29271ff16b15786d662439`  
本地入口：`bash scripts/yousician_benchmark/run_local.sh`

你是负责该仓库的 ML systems engineer。请直接在工作区完成代码修改、测试和性能基准，不能只输出建议或伪代码。

目标：提高 AKT 和 AKT-FMKC 的训练吞吐量，解决 GPU 利用率低、单 Block 更新、重复构造 Attention Mask 等问题，同时保持两个模型的科研比较公平。先排查本地测试慢的实际原因，再优化真实数据训练路径。

- 首先运行 `git status --short`、`git branch --show-current`、`git rev-parse HEAD`，检查当前分支及未提交修改；不要覆盖用户已有工作，不要 reset、force push 或自动提交/推送。
- 以下文件和行号以基准 commit 为准；如当前工作区有变化，以实际代码为准，避免重复实现。
- 不修改原始数据、训练/验证/测试学生划分、KC 编码、模型架构及论文实验定义。AKT 与 AKT-FMKC 使用统一的优化路径和配置。
- 不将 serving KV Cache 接入训练；不删除历史上下文，不降低窗口长度、模型维度或层数来冒充性能优化。
- 保留旧 checkpoint 的可加载性；对非 `student_fields_v1` 的 pyKT 通用训练路径保持向后兼容。
- 优先实现 P0–P2。P3 是独立可选优化，仅在前面测试通过后执行；P4 不在本轮范围内。
- 如真实数据或 GPU 不可用，完成代码和 CPU 测试，明确标记 GPU/真实数据 benchmark 未运行，不得虚构加速倍数。

## 1. 已确认的源码问题

| 优先级 | 文件 | 问题 |
|---|---|---|
| P0 | `scripts/yousician_benchmark/run_local.sh` | 强制 `OMP_NUM_THREADS=1`；先跑 pytest，再跑小规模 synthetic benchmark，无法仅根据总耗时判断训练瓶颈 |
| P0 | `pykt/utils/utils.py` | `set_seed()` 无条件设置 `CUDA_LAUNCH_BLOCKING=1`；若生效会禁用 CUDA 异步执行 |
| P0 | `pykt/models/init_model.py`、`pykt/benchmark/runtime.py` | 默认仅自动选择 CUDA 或 CPU；Mac 上不会自动使用 MPS |
| P1 | `pykt/datasets/student_block_dataset.py` | `batch_size=None`，每次 yield 单个学生的一个历史拼接 Block |
| P1 | `pykt/models/akt_fmkc_runner.py` | `unsqueeze(0)` 固定实际 batch size 为 1；训练、验证、导出共享这个适配器 |
| P1 | `pykt/models/train_model.py` | 每个 Block 独立 forward/backward/clip/Adam step；每步 `loss.detach().cpu().numpy()` |
| P2 | `pykt/models/akt.py` | 每层从 NumPy 构造 causal mask，转至设备；重复创建位置距离矩阵；window mask 仍为 dense attention |
| P3 | `pykt/benchmark/runtime.py` | 默认 Adam/FP32；原版 AKT 完整 KC embedding 较大，dense gradient 和 Adam state 成本可能较高 |

正式 benchmark 默认：`block_size=128`、`cache_blocks=1`、`seq_len=128`、`d_model=256`、`d_ff=512`、`n_blocks=4`、`num_attn_heads=8`、`num_epochs=30`、`learning_rate=1e-4`。通常实际输入 T=256（128 历史 + 128 新事件），AKT 有 3 × n_blocks 个 attention 层。不得将这些默认模型超参数与 smoke test 混淆。

## 2. P0 — 基线测量、设备检查、CUDA 同步修复

### 2.1 先测量，不盲目修改

执行：

```bash
python - <<'PY'
import os, torch
print('torch:', torch.__version__)
print('cuda:', torch.cuda.is_available())
print('mps:', hasattr(torch.backends, 'mps') and torch.backends.mps.is_available())
print('threads:', torch.get_num_threads())
print('CUDA_LAUNCH_BLOCKING:', os.environ.get('CUDA_LAUNCH_BLOCKING'))
if torch.cuda.is_available(): print('gpu:', torch.cuda.get_device_name())
PY
python -m pytest -q --durations=20 \
  tests/test_yousician_akt.py tests/test_akt_fmkc_incremental.py
```

`run_local.sh` 不是正式数据训练：先执行 6 个测试文件；smoke 使用 20 个学生、每人 9 个事件，2/4 个训练学生、两个模型、1 epoch、d_model=16、n_blocks=1、block_size=seq_len=4。其后的 analyze、export、dry-run 也应单独计时。用下列命令隔离 smoke：

```bash
OMP_NUM_THREADS=1 python examples/benchmark_yousician_fmkc.py smoke \
  --run_dir "$(mktemp -d)/synthetic"
```

给 `run_local.sh` 增加清晰的阶段名称、耗时输出（pytest/smoke/evaluate/analyze/export/collect），保留其完整原有检查。线程设置改成尊重用户环境变量，例如 `export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}`，默认 1 仍可用于小规模测试；不要声称仅增加线程数就会加速。

### 2.2 删除 seed 函数中的强制 CUDA blocking

在 `pykt/utils/utils.py:set_seed()` 删除无条件设置 `CUDA_LAUNCH_BLOCKING=1` 的逻辑。不要静默清除用户显式设置的调试环境变量。保留随机种子和当前确定性相关配置；如要调整 cuBLAS workspace，另做实验，不混入本次默认修改。

在训练开始日志和 `runtime.environment()` 中记录实际 model device、线程数、CUDA/MPS 可用性、CUDA blocking 状态、precision、batch size；GPU benchmark 另记录 CUDA 设备名。确保 `--require_cuda` 语义不变。

MPS 自动支持不是本次必须项：目前 Mac 默认 CPU，应明确打印原因。若实现可选 `--device cpu|cuda|mps|auto`，必须贯穿 train/evaluate/checkpoint load，检查所有设备硬编码，保留 HPC `--require_cuda`，并实测 MPS 后才启用。不要仅改 `init_model.py` 一行。

### 2.3 实现可复现的训练 microbenchmark

新增 `scripts/yousician_benchmark/profile_training.py`（或仓库已有同等入口），支持 AKT/AKT-FMKC、device、batch size、block size、cache blocks、seq len、d_model、n_blocks、vocab size、warmup steps、timed steps、seed。

使用固定随机输入或现有 prepared data，含 history / loss mask，分别统计数据取样、host-to-device、forward、backward、gradient clip、Adam step、端到端吞吐。默认关闭 profiler instrumentation 进行 throughput 测试；CUDA 用 warmup 后同步计时，细分阶段用 CUDA Events 或独立 profiler run，避免每步额外 synchronize 污染主 benchmark。输出 JSON（硬件、参数、new supervised events/s、optimizer steps/s、峰值显存、各阶段耗时）。基线和优化使用同样输入与硬件；合成 benchmark 不能替代真实数据结果。

## 3. P1 — 真正的多学生 Batch Training（核心修改）

### 3.1 数据集与 batching

修改 `pykt/datasets/student_block_dataset.py`，保持 `StudentBlockCache` 的 raw-event replay 语义：每个 Block 包含同一学生历史上下文 + 新事件，只有新事件参与直接监督。它不是 KV Cache，不能用 detached K/V 替代。

实现 configurable `batch_size`（建议默认 1 兼容已有实验，正式新 benchmark 可显式使用 8/16/32），并保持旧 `batch_size=None` 的单样本兼容路径，或提供等价兼容适配器。

建议以独立的 batch iterable / collate 为基础：每次从不同学生取一个 chronological block，保持各自事件顺序；每个学生的历史严格隔离。短学生结束后替换为下一个学生；每 epoch 不漏、不重复任何监督事件，最后一个不完整 batch 也必须处理。保留可重复的学生 shuffle 和 seed/epoch 行为。避免先把全部 overlapping blocks 复制进内存。

- `attrs`: `[B,T,F]`，右侧 padding 用 0。
- `response`: `[B,T]`，padding 用 -1 作为原始标签标记；送原版 AKT embedding 前映射为安全的 0。
- `pid`: `[B,T]`，padding 用 0；`loss_mask`: `[B,T]`，历史及 padding 均为 False。
- `valid_mask`: `[B,T]`，真实历史和新事件为 True；明确区分 valid mask 与 loss mask。
- `uid`、offset、真实长度、事件起始索引等元数据保留逐学生信息，供验证及逐事件导出使用。
- 只使用右 padding，不把 padding 或其他学生的事件加入有效历史；通过因果性保证真实位置不受尾部 padding 影响，并加入测试验证。若引入显式 key-padding mask，正确处理无可见历史的 attention 行及全遮挡行，避免 NaN。
- 首轮仍用 `num_workers=0`。原 Dataset 明确不支持多 worker；不要直接改成 4。后续如果需要，必须先实现按学生分片的 worker sharding，避免重复事件。
- 若采用 DataLoader collate 的简化实现，可允许同一学生不同 Block 位于同 batch，但其计算和历史必须独立；这会改变原逐 Block 更新时序，需在文档标明。优先采用不同学生并行。

### 3.2 共享训练和评估适配器

修改 `pykt/models/akt_fmkc_runner.py:forward_field_batch()`、`field_batch_loss()`，兼容 `[T,F]` 与 `[B,T,F]` 输入，不再无条件 `unsqueeze(0)`。按模型实际设备一次传输 batch，原版 AKT 不需要传输 attrs 时可跳过。确保 AKT 使用 pid，FMKC 使用 attrs + pid。不能将 -1 直接送入 AKT 的 response embedding；安全化输入但保留原始标签/监督 mask。

原版 AKT 与 FMKC 必须使用相同监督事件集合。历史事件可以通过 attention 参与梯度；不能将其 detach 或 no_grad。所有有效事件的 BCE、difficulty regularization 和梯度必须有限。

**特别注意 loss 尺度：** 目前每个 Block 的目标为 `mean(BCE_new) + l2 * sum(mu_new^2)`。直接将 B 个 Block 拼成一个 batch 并对所有 mu 求和会放大正则项；也不能默默将每事件加权目标替换为每 Block 加权目标。推荐默认保持单 Block 目标，取 batch 内非空 Block 的目标均值：

```text
loss = mean_over_blocks(mean_over_new_events(BCE) + l2 * sum_over_new_events(mu^2))
```

可给 `AKT.forward()` / `AKTFMKC.forward()` 增加可选 per-block regularization 返回（保持原有 API 默认返回标量），或以其他清晰方案统一计算。不要为实现正则化而重复模型 forward。检查单 Block 原值、B=1 梯度等价性、B>1 梯度等于各独立 Block 梯度均值（dropout=0，参数不变，无梯度裁剪）。若提供 event-weighted 模式，必须显式配置并记录，不能作为无声默认变更。

Batch 增大改变每 epoch optimizer step 数及 SGD/Adam 更新轨迹；不要求 B>1 训练与原 B=1 权重逐位相等，也不要自动线性缩放学习率。科研正式对比需使用相同 batch、LR、loss reduction、训练学生和 early stopping 规则，并单独报告 batch=1 reference 与新 batch 的效果。

### 3.3 训练配置及评估导出

追踪并修改 `pykt/benchmark/runtime.py:DEFAULTS/train/evaluate`、`examples/benchmark_yousician_fmkc.py`、必要的 factory/runner 调用点、HPC 使用文档和脚本。给 prepare/experiment_config 增加 `--batch_size`；旧 config 缺失时 fallback 为 1。不要将 batch_size 传给 AKT 构造器；它属于 loader/training config。配置指纹必须涵盖新参数，已有运行目录的锁和数据完整性检查保留。基准修改后使用新 run_dir，不绕过 code identity 检查。

`runtime.evaluate()` 当前依赖单个 `uid`、`len(batch['response'])`、一个连续的 `position`。若启用 batched evaluation，必须按每个样本真实 offset/事件索引导出，按学生维护 `seen`、position，保证每条记录对应正确 label、KC、pid、history length、event index；不能把 flatten 的 predictions 与其他学生的 metadata 错配。可以先保留评估/导出 `batch_size=1`，作为更安全的第一步，训练 batch 与 eval batch 分开记录；不得把尚未支持的 batch size 传入旧导出逻辑。以后若批量评估，再补足测试。

训练器中每 batch 执行一次 zero_grad(set_to_none=True)、forward、backward、gradient clip、optimizer.step；减少每 step 的 `loss.detach().cpu().numpy()` GPU 同步：用 detached device scalar 累积，在 epoch 末集中转 CPU，保持旧日志 loss 的 batch mean 定义并标明。监督事件计数用 CPU mask，避免 GPU 同步。保留每 epoch validation、checkpoint selection、early stopping 和已有日志格式。必要时记录每 epoch 新增 events/s、实际 optimizer steps、batch size、epoch train/validation 各自耗时。

## 4. P2 — Attention 静态 Cache（保留原数学逻辑）

修改 `pykt/models/akt.py:Architecture.forward()`、`TransformerLayer.forward()`、`attention()`（检查所有调用者）。

当前每层使用 `np.triu(np.ones(...))` 生成 mask，并 `torch.from_numpy(...).to(device)`；每层 `attention()` 重建 `arange`、transpose、position distance。这些不依赖参数，可在训练和评估中安全复用。

- 使用 PyTorch 在输入设备直接生成位置差值矩阵，并构造 inclusive causal mask（允许当前）和 strict causal mask（只允许过去）；保持原 `seq_len` 边界：inclusive 距离 0..W-1，strict 距离 1..W。
- 优先在每次 `Architecture.forward()` 构造一次公共 mask/distance 并传给全部层；如需跨 step 缓存，用有界 cache（例如 LRU 8/16 entries），key 必须覆盖 T、device、dtype（位置距离矩阵）、window 和 mask 类型。缓存不注册为持久 checkpoint 参数，不持有 autograd graph；设备切换及 shape 变化不能复用错误 Tensor。
- 保持 `zero_pad`、全遮挡的首行、原 distance-based score decay、`pdiff` 分支、dropout、softmax、梯度 detach 语义。原 `attention()` 的 softmax/cumsum/sqrt/exp 不能用标准 SDPA 或 FlashAttention 直接替换。
- 如果改动 forward signatures，保持现有独立调用和 `forward_step()` 增量推理兼容；既有 hook 测试也需通过。
- 测试 `seq_len=None/1/3/128`、T<W/T=W/T>W、CPU/CUDA（可用时）、不同 dtype/shape、严格与 inclusive mask、padding、不泄露未来 response。与未优化实现相同权重、dropout=0 的输出和梯度用合理容差比较。

注意：静态 mask cache 不改变 dense attention 的 O(T²) 复杂度；本阶段不声称实现 O(TW) local attention。

## 5. P3 — 可选 GPU 优化（默认关闭，单独测试）

仅在 P0–P2 验收后尝试：

- CUDA 支持时测试 `Adam(fused=True)`（保留标准 Adam fallback），报告实际是否启用、速度、数值及 checkpoint 兼容性。
- 可选 `--precision fp32|bf16`，默认 fp32。优先 BF16 而非直接 FP16：原 AKT 使用 `-1e32` mask 常量，FP16 会溢出；attention 距离衰减、softmax、BCE/regularization 需要显式评估精度，必要时 FP32 执行。不能假定 `binary_cross_entropy` 在 CUDA autocast 内安全，应在 autocast 外以 FP32 计算 BCE 或采用经过等价验证的 logits 路径。检查 finite loss、梯度、概率和 AUC。
- 实测原版 AKT 的 embedding 参数量、gradient/optimizer state 成本，不能仅因 vocab 大就默认使用 SparseAdam。当前网络、dense gradient、全参数 gradient clipping 和 Adam 语义均受影响；SparseAdam/参数拆分另开任务。
- 可在 GPU 场景测试 pin_memory、non_blocking transfer；只有在实际 pinned batch 时才期待异步传输收益。

P4（本轮不实现）：真正的局部 AKT attention kernel、Triton、自定义 fused distance-decay attention、训练用近似 KV cache、截断梯度等。这些涉及新计算或训练语义，须独立验证。

## 6. 强制测试及验收

新增或扩展 `tests/test_student_batch_training.py`（按现有测试布局调整）、`tests/test_yousician_akt.py`、benchmark export 测试：

1. batch=1 保持原数据、mask、预测、loss、梯度（dropout=0）和 checkpoint 加载行为。
2. batch=2/4，包含不同学生长度、首 Block、历史 Block、短尾 Block、不同有效事件数、最后不完整 batch；每 epoch 新监督事件恰好覆盖一次，历史隔离且学生顺序可重复。
3. 同一 batch 的有效位置预测与分别 forward 一致；padding 和其他学生数据不影响目标学生结果；未来 response 改变不影响当前预测；正则项尺度不随 B 无意放大。
4. 两模型均能完成 train/valid/checkpoint load/evaluate；无 NaN、无负 embedding index；旧配置可运行；非 student-fields 通用模型无回归。
5. 导出预测逐学生与原始标签、KC、event_index 对齐，不漏不重；如果评估暂时保持单样本，测试训练 batch>1 → 单样本导出完整链路。
6. 静态 mask/position cache 与原公式结果、梯度一致；增量推理、serving 测试保持通过。
7. 保留所有既有 smoke、status、dry-run、analysis、export 检查。新增 batch>1 smoke 入口或测试；现有 smoke 默认 batch=1 仍可运行。

运行（若仓库环境支持）：

```bash
python -m pytest -q --durations=20 \
  tests/test_benchmark_prepare.py tests/test_benchmark_metrics.py \
  tests/test_vector_kc.py tests/test_yousician_akt.py \
  tests/test_akt_fmkc_incremental.py tests/test_fmkc_serving.py
# 再执行所有新增测试
bash scripts/yousician_benchmark/run_local.sh
```

性能验收：用相同固定输入/模型/硬件运行 old B=1、new B=1、new B=8/16/32（显存允许时），AKT、AKT-FMKC 分别测量。记录 warmup、至少三个重复测量或明确样本数、median events/s、epoch wall time、peak GPU memory、optimizer steps。另在真实 prepared 数据可用时测量相同监督事件预算下的训练时间及 valid AUC/ACC；不能只比较每步速度（不同 batch 的每步监督事件数量不同）。没有 GPU 时只报告 CPU 结果，并提供待执行 CUDA 命令。

不要将任意预估加速倍数设成硬性验收条件；目标是减少不必要的工作、提升实测 throughput，并保持正确性。若某优化没有收益，记录结果并默认关闭或撤销该优化。

## 7. 最终交付

请在仓库新增或更新 `docs/yousician_training_optimization.md`，并在最终回复中提供：

- 实际修改文件、实现内容、关键设计选择（尤其 batch scheduling、loss reduction、eval/export 是否保留 B=1）。
- 完整测试结果及未通过/未执行的项目。
- 基准表：model、device、batch size、supervised events/s、step/s、epoch time、peak memory、valid AUC/ACC（可用时）；说明 synthetic/real 区别。
- 可直接复制执行的本地 smoke、正式 prepare/train/evaluate、性能基准命令；正式 prepare 必须显式使用新的 `--batch_size` 和全新 run_dir。
- 尚存风险与后续优化；不得报告未经测量的速度提升。

完成代码和验证后停止，不自动提交或推送，不启动无边界的长期完整训练。
