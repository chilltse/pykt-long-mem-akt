# Yousician 新数据集预处理

原始 `yousician` / `yousician_fmkc` 不变。新增两个数据集，在仓库根目录执行：

```bash
cd examples
python data_preprocess.py -d yousician_multi_error --model_name akt_fmkc
python data_preprocess.py -d yousician_future --model_name akt_fmkc
```

默认共同读取 `../data/yousician/yousician_ukulele.json`，不需要复制原始 JSON。
若原始数据不在此处，用 `-f /path/to/yousician_ukulele.json`。
可用 `--output_dir`、`--config_file`、`--seed`、`-k` 指定其他路径和划分。
默认 20% student-disjoint test / 剩余学生 5-fold，seed=1024；词表只在每折训练学生上拟合。

生成位置：`data/<dataset>/student_sequences.json`、`student_fold_0.json` 至
`student_fold_4.json`、`preprocess_audit.json`，同时将数据集配置注册到
`configs/data_config.json`（或指定的配置文件）。重复执行会重建该变体的输出文件。

## yousician_multi_error

四字段 KC 不变：`prev_frets | prev_strings | frets | strings`。
保留每一个合法的谱面事件（包括不可听见事件），只有原本无法解析的谱面事件
按旧规则跳过。事件仍为三元组 `[attributes, question_identity, response]`，
但 response 改为两个整数 `[pitch_label, timing_label]`：

| 标签 | Pitch | Timing |
|---|---|---|
| 0 | 完全正确（reason=0） | -10 <= timing_offset <= 10 |
| 1 | 部分正确（5/6/8/9/10） | timing_offset < -10 |
| 2 | 完全错误（2） | timing_offset > 10 |
| 3 | Missing（3） | Missing（3，优先于 offset） |
| -100 | 无效监督（4/12 或未知码） | 无效监督（4/12、未知码或不可用 offset） |

Timing offset 单位为厘秒（10ms）。阈值固定 ±100ms，边界恰好 ±100ms 归正确。
缺失/非法 timing_offset 只屏蔽 Timing；offset 数组长度不匹配时整个记录的
offset 不用于推断，保留 Pitch。reason=3 表示未检测到 onset，不代表已证明学生未弹。
reason=5 可能包含多弹音符，部分正确是操作性标签而非精确的正确音符比例。
reason=4/12 为不可听见而非确定的收音故障，两维均为 -100。

新格式 `student_fields_multi_error_v1` 不允许进入旧二分类训练器，
因为当前 AKT/FMKC 的响应嵌入只有 0/1 两类，且只支持右侧 padding。
双头模型训练需实现以下规则（本次只改预处理）：

- pitch_valid = pitch_label != -100，timing_valid = timing_label != -100；
- history_valid = pitch_valid | timing_valid；
- target mask = new_block_loss_mask & valid（每个头分别计算）；
- CrossEntropyLoss(ignore_index=-100)，全 mask 的头/批次安全跳过；
- -100 不得作为 embedding 索引、不得 clamp 成错误响应；两头均无效的事件
  不作为历史响应 K/V 或知识更新，保留该事件的原始时间位置及谱面字段。
  若仅一头无效，另一头的可靠响应仍可使用。
- padding 与不可观测响应须使用独立 mask；-100 不等于 -1 padding；
  不要通过分割乐曲来处理，采用批量张量布尔 mask。

无须存储重复的布尔 mask 列，因为可以从 -100 在 collate 时向量化生成。
`preprocess_audit.json` 记录标签、不可听见、完全/部分 mask、未知码及
各 reject reason 的零/无效 offset 统计，供后续验证占位值和数据分布。

## yousician_future

标准二分类数据格式 `student_fields_v1`，六字段均由谱面而非实际演奏响应决定：

```text
prev_frets | prev_strings | frets | strings | next_frets | next_strings
```

首事件 prev、末事件 next 用 `inf|inf`，不跨原始 exercise record。
若存在非法谱面事件，prev/next 都遵循已有“最近保留的合法谱面事件”策略。
原始 binary response 定义保持不变：reason=0 为 1，其余为 0（**包括 4/12**），
这样与旧 yousician 做纯 KC 结构消融时不会混入标签清洗所产生的变化。
不可听见的原始位置也全部保留；如果要比较 mask 后的二分类模型，
需同时对基线及 future 引入同一 mask 策略，不应仅清洗其中一个。
六字段词表和 question ID 在训练折拟合，验证/测试未见身份走原有 UNK。
下一谱面事件是已知输入，不使用下一事件的实际演奏结果。

## 测试

```bash
python -m unittest discover -s tests -p test_yousician_variants_preprocess.py
```

测试使用合成数据，验证 ±100ms 边界、各错误码、mask、不跨 exercise、
原始索引与标签对齐、二分类定义保持、两个变体相同划分及独立 config 注册。

## yousician_context（九维上下文、三种共享技能类型）

```bash
cd examples
python data_preprocess.py -d yousician_context --model_name akt_fmkc
```

仍读取同一份 Yousician JSON，生成 `data/yousician_context/` 并自动注册配置。
数据格式仍为 `student_fields_v1`，二分类 response 与原始 Yousician 完全一致：
reject_reason=0 为 1，其余为 0（包括 4/12；与 legacy 进行纯 Encoder 对比）。
这不是新的双错误数据集；不使用 timing_offset 作为输入。

九维字段顺序：

```text
prev_frets | prev_strings | prev_duration |
frets | strings | duration |
next_frets | next_strings | next_duration
```

基础技能类型只定义 Frets、Strings、Duration 三类。
Duration 是原始谱面分类值，单位厘秒（例如 70 对应 700ms），并非 IOI、实际演奏时值或 timing_offset；
不重分桶、不转成秒，也不将错误响应作为输入。无效时值保留事件，字段为 JSON null，
经现有 loader 转成 MISSING=2。Question ID 使用 `missing` 标明缺失。
前后文严格在同一 exercise record 的保留谱面事件内计算；首尾缺少的字段全部为 inf。
遇到旧解析器无法解析的谱面事件，仍按原规则跳过，Duration 通过原始事件索引读取，
避免过滤后标签或时值错位。

每折 `encoding.fields` 保持 9 个映射以兼容旧 FMKC loader，但同类型前/中/后三张映射
完全一致，且仅在该 fold 训练学生的谱面信息上拟合。因此既可以用 9 个独立的 Embedding
Table 做 baseline，也可以只创建 3 个共享的 Table：

```python
field_group_indices = [0, 1, 2, 0, 1, 2, 0, 1, 2]
context_offsets = [-1, -1, -1, 0, 0, 0, 1, 1, 1]
current_fields = [3, 4, 5]
```

每折另存 `encoding.base_questions` 和 `encoding.base_question_indices`，提供当前三维
KC 的独立训练词表；全九维 Question ID 仍存于 `encoding.questions`。
进行 current-only 消融时，不仅要选择第 3/4/5 列，还应以三维 base question ID
替换原九维 pid（如模型使用 question scalar），避免借由 pid 间接获得上下文。
当前 loader 默认仍使用九维 pid；共享 Embedding、关系转换矩阵及 current-only 视图
由后续模型实验实现，本次不修改模型。所有旧数据集的字段词表策略不变。

`preprocess_audit.json` 额外包含原始 duration 分布、缺失/非法 duration 数量、
有效 exercise record 数量；可验证边界与处理覆盖情况。
