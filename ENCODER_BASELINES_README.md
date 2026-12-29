# AKT-FMKC encoder comparison

Primary target (v3): chilltse/pykt-long-mem-akt, feature/akt_aktfm_experiment, commit 2dc28d11442d0fb9f55aa110fcc17d2e5ba53708. Also uses the default legacy API on feature/akt_fmkc_efficiency without requiring encoder_backend. The experiment branch is the one exercised below.

Extract into the repository root with unzip -o to replace the two earlier overlay Python files and README; adds one integration-check script. The repository's original akt_fmkc.py, runner, AKT backbone and dataset loader are not modified.
Use your existing pykt conda environment. No new graph-library packages needed.

## Self-test
```bash
python -u examples/compare_encoder_baselines.py --self_test
```
Checks synthetic forward, gradient, padding and replay masks, unseen KC, NoID invariance and current-response causality for all six variants with and without drift.

Optional end-to-end integration check (uses temporary synthetic prepared data, trains each model 1 epoch for none and response, then deletes temporary outputs):
```bash
python -u examples/test_encoder_baselines_integration.py
```
Expected: PASS all integration checks.

Branch compatibility: the experiment branch has no encoder_backend constructor argument and no _validate_question() helper. V3 uses the default constructor and a fallback validation method. Its original runner clamps -1 padding responses to zero; the overlay uses an identical adapter for all six models, preserving -1 padding and selecting only valid, newly supervised events. The original per-block BCE, regularization and checkpoint rules remain. The selected branch/commit are logged and recorded in protocol.json.

## Quick pilot
Use the existing prepared dataset config for a training scale, e.g. 60 students:
```bash
python -u examples/compare_encoder_baselines.py \
  --data_config /YOUR_RUN/prepared/fold_0/train_60/data_config.json \
  --output_dir encoder_pilot/none_fold0_seed3407 \
  --models fmkc fmkc_full sum nonlinear rgcn rgcn_noid \
  --drift none --num_epochs 3 --batch_size 8 --log_every 50 \
  --valid_students 20 --test_students 30 --require_cuda
```
For a prepared non-benchmark dataset, pass its configs/data_config.json and --dataset_name (e.g. pianokt).
For full validation/test sets omit the student cap flags. Caps are fixed, identical sampled students across variants (holdouts only). Use full holdouts and more epochs/seeds/folds before drawing final conclusions.

If preparation is needed:
```bash
python examples/benchmark_yousician_fmkc.py prepare \
  --raw_file /PATH/TO/Yousician.json --run_dir /PATH/TO/NEW_RUN \
  --train_student_sizes 60 --fold 0 --seed 3407
```

For a second matched experiment use --drift response and a new output directory. With response drift, fmkc_full also expands the original FMKC drift heads. SUM/RGCN replace the base encoder while retaining the original low-width drift embeddings and heads. Thus drift=none is the cleanest base-only comparison.

Variants:
- fmkc: original factorized concat-linear, field_dim=32 by default
- fmkc_full: original AKTFMKC with field_dim=d_model
- sum: independent d_model-sized embeddings per field, elementwise sum
- nonlinear: original low-width FMKC base plus residual GELU MLP; hidden dimension defaults to d_model (override --nonlinear_hidden).
- rgcn: MPKT-inspired two-layer typed bidirectional question/field-value graph, ReLU, relation-specific weights and train-only topology; learned known KC ID plus field messages; unseen KC uses zero ID and known field messages. This is not the complete MPKT model or an exact reproduction.
- rgcn_noid: same two-layer typed graph without a learnable question-ID table; initialize train and query question nodes by a shared projection of their field embeddings. Even for new KC combinations the initialization is compositional. With drift=none, the base prediction does not use question PID; enabling drift still uses the inherited question difficulty scalar.
All share AKT, response embedding, block replay, event masking, Adam, validation checkpoint selection, and identical student splits. The experiment entry point now implements the student-block training loop locally to log batch-level progress: same field_batch_loss, Adam, gradient clipping 5, validation AUC improvement >0.001, patience 10 and best checkpoint. Single-class validation fails explicitly; increase validation students. New graphs are built from training student encoded attributes only; no correctness labels.
Unknown field IDs retain the repository's existing training vocabulary convention.

## Live progress
Three epochs mean three complete passes over training blocks, NOT three batches. Default runs six models sequentially on one GPU. Select a model with --models nonlinear (or any subset).
Logs go to stdout (flushed) and each model's train.log. In another terminal:
```bash
tail -f encoder_pilot/none_fold0_seed3407/nonlinear/train.log
```
--log_every 50 reports the first, every 50th and final batch, including training loss, running mean loss, elapsed time and epoch ETA. Use --log_every 1 for every batch (more logging overhead). Dataset counts, model start, validation progress, epoch metrics, checkpoint updates and final test metrics also print. epoch_metrics.json is updated after each epoch. No extra dependencies.

Results: per model train.log, metrics.json, epoch_metrics.json, and qid_model.ckpt; comparison.csv includes test/validation AUC, test ACC, unseen KC AUC, novel combinations (all field values known), unknown-field AUC, trainable parameter count and elapsed training seconds. protocol.json records exact sampled students and hyperparameters. Ranking should prioritize validation AUC, not repeated test tuning.
Set --models to run a subset. Existing variant output folders are intentionally not overwritten; use a fresh output root for reruns. Do not run multiple processes into the same output directory concurrently. For an interrupted serial run, keep completed variant directories, move aside the incomplete variant directory and rerun only unfinished variants using the same protocol and --models. A new version of the runner should use a fresh output root. The pilot is not parameter-matched (the difference is explicitly measured).

Verification on Linux CPU, PyTorch 2.7.1+cpu: 12/12 model forward/backward self-tests passed (six models × none/response). The packaged integration test also passed for both drift modes using real AKT, AKTFMKC, student-block loader source from the target commit and its seed function. It confirmed checkpoint reload, log/CSV creation, 13 supervised training events (no replay double-count), 10 validation events, 11 test events including 4 unseen KC events (2 novel combinations + 2 unknown-field events) per model. Test harness isolated those modules from unrelated pyKT package imports. No Mac, CUDA or actual Yousician performance run was done; run the self-test on your local environment first.
