# Yousician context: 4 种 RGCN 快速对比

适用于 feature/akt_aktfm_experiment、已生成二分类 `yousician_context`。
不需要重新预处理完整数据集；也不覆盖已有 data_config 或任何训练产物。

```bash
cd examples
python compare_context_rgcn.py --self_test
python -u compare_context_rgcn.py --dataset_name yousician_context \
  --train_students 30 --valid_students 5 --test_students 5 \
  --num_epochs 3 --batch_size 8 --fold 0 --seed 3407 \
  --output_dir results/context_rgcn_train30 --require_cuda
```

30 指训练学生，另外默认取 5 名 validation、5 名 test（同一个原始 fold，互不重叠）。
如需固定完整 holdout，设置 `--valid_students 0 --test_students 0`。训练抽样采用
现有 benchmark 的 seed=1024 shuffle/train pool prefix，验证测试分别用 seed 1024/1025。
只从预处理文件选择所需学生，逐学生流式读 JSON，不把约 1151 万交互全部载入内存。
选完训练学生后重新拟合共享 Frets/Strings/Duration 词表和三种 Question ID；
其余学生和全量 fold 词表不会进入训练 graph。四组共用事件顺序、抽样、超参和模型随机种子。

| Model | 实际输入 | Question ID / RGCN 技能关系 |
|---|---|---|
| rgcn_6 | Previous+Current 6 字段 | 6-field Q/KC graph |
| rgcn_9 | Previous+Current+Next 9 字段 | 9-field Q/KC graph |
| rgcn_3_pre | Previous+Current 6 字段 | Current 3-field Q/KC graph + pre→cur local edge |
| rgcn_3_pre_next | Previous+Current+Next 9 字段 | Current 3-field Q/KC graph + pre→cur、next→cur local edges |

前两组复用 `AKTEncoderBaseline(variant="rgcn")`（每个字段独立的参数表）。
后两组使用当前三维节点的共享 RGCN 计算三个位置的基础表示，
用独立的 pre/next 线性关系转换矩阵将相邻谱面节点消息聚合到当前节点。
这是 MPKT-inspired 的局部关系结构，而非 MPKT 论文完整 Modified GGNN + session graph 的复现。
没有使用未来实际演奏 response、timing_offset 或其他学生表现标签。
记录首尾的 inf 为边界，不发送 transition 消息；现场相邻事件已由预处理固定，
不跨 exercise/缓存 block 寻找邻居。没有合法训练 Q ID 的邻居由 field values 归纳编码，ID=0。
消息平均后加当前节点表示再 ReLU，避免加入 next 后仅因增加一条消息而加倍量级。

默认 drift=response 与旧 encoder 对比脚本一致；3-field 两组的 Rasch/difficulty
只使用当前三维 PID 及 current attributes，6/9 组则使用自己的 6/9 维 PID。
如果想专门检验 graph encoder，不让 drift 参与，另开输出目录使用 `--drift none`。
独立/共享参数表和 Question identity 也是结构差异，结果不应直接归因于单一关系矩阵。

`--models rgcn_6 rgcn_9 rgcn_3_pre rgcn_3_pre_next` 可选个别模型；
多 GPU/Slurm 并行任务请使用独立输出目录，避免写入同一 comparison.csv。
输出每个模型的 checkpoint、metrics.json、epoch_metrics.json、encoding.json、
model_params.json、train.log，公共 protocol.json（学生 ID/事件数/词表/seed）和 comparison.csv。
按 val AUC 选择 checkpoint。各模型测试 novel/unseen 分组统一基于完整九维 context
是否在选中训练学生的词表中出现，与各模型自己的 Question ID 无关；整体 AUC/ACC/BCE
在完全相同的测试事件上计算。正式实验需要更多验证/测试学生和多个 seeds/folds。

测试：
```bash
cd examples
python compare_context_rgcn.py --self_test
python test_context_rgcn_integration.py
```
后者使用微型数据各训练 1 epoch，覆盖 drift=none/response、四模型、checkpoint、
监督事件数量和相同测试分组。另有 `tests/test_context_rgcn_data.py` 数据层回归测试。
