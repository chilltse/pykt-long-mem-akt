# 三种 KT checkpoint × 局部位置校正（两个随机种子）

与 full_2seeds patch 配套，也支持原来的 30 学生 noid runner checkpoint。
恢复 checkpoint 必须严格匹配保存的 encoding、ID 开关、drift、网络超参。
不重新训练 KT。只使用已有验证集拟合校正参数，测试集评估。
采用之前的 compare_part_position_decay.py：raw、local_last、local_mean、
local_decay_learned，不加入曲目级难度或曲目整体监督信号。
训练学生正确率作为 prior，严格相同曲目/Part/完整模式/谱面位置，历史
仅来自严格早于当前时间的尝试。无历史位置保持原始预测。
位置匹配与采样顺序保持原始实现，decay 支持 t/f 字符串。

从仓库根目录：
```bash
python examples/compare_part_position_decay.py --self_test
sbatch --export=ALL,JOB3407=TRAIN_ARRAY_ID_1,JOB42=TRAIN_ARRAY_ID_2 \
    scripts/yousician_benchmark/context_rgcn_position_cross.sbatch
```

6 个 array task，0–2 seed3407，3–5 seed42，每组依次为：
rgcn_3_pre_next_noid（scalar）、rgcn_3_pre_next、rgcn_3_pre。
每个任务检查训练输出 metrics.json 和 checkpoint 是否存在。默认 32G、
1 GPU、24h、最多2并发。若训练尚未结束，提交时可添加
--dependency=afterany:TRAIN_ARRAY_ID_1:TRAIN_ARRAY_ID_2；
失败的训练 task 不会被当做完成模型校正。

汇总：
```bash
python scripts/yousician_benchmark/collect_context_rgcn_position_cross.py --job POSITION_ARRAY_ID
```
结果目录 examples/results/context_rgcn_position_cross/fold0/。
per_seed.csv、mean_sd.csv 包含每个模型每种校正相对本模型 raw 的指标差异。
对已有 30 学生 checkpoint，可直接从 examples/ 跑 compare_part_position_decay.py
并传入实际 --checkpoint_run、--model 和独立 --output_dir。
