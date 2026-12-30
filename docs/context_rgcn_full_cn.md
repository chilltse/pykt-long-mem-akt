# 全量 Yousician context RGCN：两 seed 三种 ID/difficulty 设置

沿用已预处理九维二分类 yousician_context，fold=0；train/valid/test caps 全 0
表示各自使用原始互斥 split 的所有学生，不把验证或测试学生加入训练。
seed=3407、42 仅改变模型初始化与训练 shuffle；subset_seed=1024 固定。
不重做预处理。仍采用原 runner 的 200 epoch 上限、patience=10、min_delta=0.001，
验证 AUC 保存 checkpoint，batch size=8。输出完整评估及共同九维 novel 分组。

六种输入/图结构各有三种设置（18 arms/seed，共36次）：
- rgcn_6：pre+cur 六维组合图
- rgcn_9：pre+cur+next 九维组合图
- rgcn_3_pre：pre→cur
- rgcn_3_pre_next：pre→cur 与 next→cur
- rgcn_3_cur：仅当前三维，无 transition
- rgcn_3_next：cur+next 六个输入字段，只有 next→cur
每组三个 array index 顺序为原名 (ID vector + response drift)、_noid
(无 ID vector + 原有 response drift)、_noid_nodrift (无 ID vector、无 PID scalar/难度头)。
response drift 原本已经实现 c + mu(pid)*linear(fields) 及响应特异漂移，mu 零初始化；
未知 PID=0 的 scalar 被屏蔽，训练词表拟合不涉及 holdout。在三维图中 PID 是当前
三维组合而非全九维组合。所用 next 属性仅来自已知乐谱，而非未来 response。
保留历史 _noid 的定义；这里没有重复引入 scalar。

从仓库根目录执行（或在 examples 下提交）：
```bash
python examples/compare_context_rgcn_noid.py --self_test
python -m unittest discover -s tests -p test_context_rgcn_data.py
sbatch scripts/yousician_benchmark/context_rgcn_full_seed3407.sbatch
sbatch scripts/yousician_benchmark/context_rgcn_full_seed42.sbatch
```
每个 seed 是独立 Slurm array，默认同时至多2个 GPU（两 array 共4个）；
可命令行覆盖 --array=0-17%1、--mem=48G、--time=48:00:00（若集群允许）。
默认资源 GPU partition、32G RAM、24h，沿用 benchmark 示例。单任务单模型，
每个 task 输出独立目录，不覆盖其他任务。24h 内未 early stop 的任务可能超时；
原 trainer 只保存验证最佳权重，不支持完整 optimizer/epoch resume。
先用 --array=0%1 测具体硬件的 epoch 时间，再按需要提交剩余 index。
选定部分 index 不会重复训练已完成的模型。记录每个 array job ID。

完成后，从仓库根目录：
```bash
python scripts/yousician_benchmark/collect_context_rgcn_full.py --job3407 JOB_ID_1 --job42 JOB_ID_2
```
输出 per_seed.csv 和 mean_sd.csv，缺失任务明确列出，单 seed 不计算 SD。
