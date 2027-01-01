# Yousician DeepIRT: 9-dimensional dynamic skill experiment

Requires the existing V3 ukulele skill tagger, canonical prepared
`yousician_context` fold, raw Yousician JSON and
`pykt/benchmark/yousician_cdm_data.py` (the existing NeuralCDM data pipeline).
No dependency on the earlier Numerical Fix or Robust V2 NeuralCDM patch;
no change to existing KT models or processed data. Python 3.7+, PyTorch,
NumPy, pandas, scikit-learn; no new external package.

From the project root:

```bash
bash scripts/yousician_benchmark/deepirt_skill_experiment.sh --self_test
bash scripts/yousician_benchmark/deepirt_skill_experiment.sh --device cuda --preflight_only
bash scripts/yousician_benchmark/deepirt_skill_experiment.sh --device cuda
```

Default: all three models in sequence, original fold 0, model seed 3407,
same subset seed 1024, train 30 / valid 5 / test 5 students, max 40 epochs,
patience 10, batch 8 students, chunk length 128, memory 50 x 32, Adam .001.
Use `--num_epochs 3` for a quick smoke test.
Use `--train_students 0 --valid_students 0 --test_students 0` for the real
full original fold; `--device cpu` works for local smoke runs.
`--models DeepIRT Q-DeepIRT NCD-DeepIRT` is the default; choose one or more
to rerun just those models. Use a new output directory for every run.
No Slurm or GPU selection is hard-coded. Use your own allocation
and avoid unsupported Blackwell nodes on the legacy PyTorch stack.

## Model definitions

All three use the same PyKT DeepIRT question embedding, response-dependent
interaction embedding, memory keys, initial memory and erase/add updates.
DeepIRT retains the original question-conditioned scalar read and
prediction logit `3 * ability - difficulty`; unused original p_layer is omitted.
Local parity test compares its seen-item forward pass against the original
`pykt/models/deep_irt.py` with dropout disabled.

Q-DeepIRT and NCD-DeepIRT share nine learned fixed memory-addressing vectors
(alpha = softmax over the memory slots). Read each skill from M[t-1] using
its fixed alpha, project using a skill-specific vector, and apply sigmoid
to obtain theta in [0,1]^9. It is mathematically independent of the current
item, Q and response. The difficulty is sigmoid(linear(current item embedding))
with 9 outputs. Both use factual positive Q labels only. Unknown is inactive
(not asserted absent); original known and Q masks are exported.

Let x = Q * (theta-difficulty). Q-DeepIRT uses
`bias + 8 * sum(x)/max(1,sum(Q))`. NCD-DeepIRT adds a monotone nonlinear
residual: positive softplus weights row-normalized to sum 2, two tanh
hidden layers (64,32 by default), linear positive output. The direct
path has strictly positive slope in active margins for both models,
independent of nonlinear saturation. No learned item discrimination
in either vector model (fixed Rasch discrimination) so Q vs NCD changes
only the additional nonlinear head. For numerical stability, both vector models initialize difficulty near 0.5
and use the training-only prevalence logit as the starting intercept.
The scalar baseline uses the
original tanh scalar outputs, not the newer sigmoid scales.
Thus Q vs NCD is a clean nonlinear-head ablation; original DeepIRT vs Q
jointly changes ability read, semantic masking and prediction head,
not a pure Q-only causal ablation.

## Sequence and evaluation protocol

- Reuse existing V3 raw-prepared strict digest alignment, canonical pre+cur
  identity with raw gap adjacency, original student-disjoint fold and
  training-only catalogue IDs. Score Q is computed without outcomes.
- Every student's chronology is preserved. No random window sampling,
  no memory reset at chunk boundaries or session boundaries. During
  training use truncated BPTT: carry numerical state and detach at chunk
  boundary (weights may update between chunks); validation/test carry
  the complete history without parameter updates. Padding never writes.
- First event updates memory and is not scored, consistent with shifted KT.
  Default eval_scope=query: use existing session-boundary support fraction
  (.3) from the CDM protocol; score suffix only, and exclude students
  without a valid boundary. --eval_scope all scores every event after
  the first, including single-session students.
- This is ONLINE KT: within the query, predict t using ONLY previous
  outcomes, then reveal r[t] and update memory for t+1. It is not equivalent
  to the static NeuralCDM frozen-support query protocol. Static and dynamic
  AUCs should not be interpreted as identical-information comparisons.
- Unseen item ID=0: replace its current item embedding by mean of trained
  embeddings; use mean response-specific trained interaction embedding
  for its subsequent memory write. No held-out item parameters, user IDs,
  or outcomes are fitted. Q models retain factual Q of unseen items.
- Choose best epoch via validation overall AUC (negative BCE only if
  single class); evaluate test only at the best checkpoint. Do not
  choose models based on the test or adjust thresholds from test.
- Every model emits exactly the same ordered (uid,event,cat,y,seen) arrays;
  the runner asserts that alignment across all selected arms.
- Training BCE uses stable softplus; finite loss, logits, gradient norm
  are checked, gradients clipped to 5; preflight verifies analytic loss/gradient and the first
  real batch is cross-checked against NumPy. It also runs a real forward and
  backward on the selected device. No forced class balancing.

## Outputs

Under examples/results/deepirt_skill_train...:
- protocol.json: configuration, fold, exact student/event partition,
  actual training prevalence, chronology/evaluation policy.
- item_catalogue.jsonl.gz: canonical key, original Q and known mask,
  train-only ID.
- summary.csv: all model AUC, ACC, BCE, error PR-AUC, seen/unseen,
  predicted positive rate, prediction spread and BCE gain against
  the train-prevalence baseline (same events).
- Per arm: model.pt, history.csv, metrics.json, skill_metrics.csv,
  item_difficulty.csv (includes all catalogue IDs including cold items).
- valid_predictions.npz / test_predictions.npz: y,p,seen,cat,uid,event,
  theta,difficulty. uid indexes protocol.splits[split]; event is zero-based
  canonical index. Vectors have [scored_events,9] for Q/NCD and
  [scored_events,1] for scalar baseline. theta is the pre-response
  profile at that event, not a future label-conditioned profile.
  Use --no_save_vectors to reduce output disk usage.
- Inactive difficulty coordinates are raw unvalidated estimates, not
  established difficulty for that skill. Interpret using the item Q mask.

Self-tests: original forward parity; identical shared Q/NCD initialization;
chunk boundary equivalence; current
and future response leakage; current-item invariance of vector ability;
Q/multi-skill/zero-skill derivative masking; padding/cold items; controlled
history-dependent synthetic ability separation and same-history item-difficulty
separation; end-to-end paired raw fixture,
all three models, same query indices, finite predictions and vector shapes.

Q labels anchor output coordinates, but correlated/rare skills may still be
unidentifiable. A dynamic nine-dimensional vector does not alone establish
skill mastery validity or the effectiveness of real song recommendations.
