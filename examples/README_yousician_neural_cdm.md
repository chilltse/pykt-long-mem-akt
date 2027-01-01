# Yousician: NeuralCDM Experiment B

Requires the V3 ukulele skill tagger (interval-based position shift), canonical
`yousician_context` prepared fold and its raw Yousician JSON, Python 3.7+,
NumPy, PyTorch and scikit-learn. No edits to existing KT files or folds.
Run from repository root:

```bash
python examples/test_yousician_neural_cdm.py
bash scripts/yousician_benchmark/neural_cdm_experiment_b.sh --device cuda
```

Default: 100 training / 5 validation / 5 test students selected using the
original context benchmark fold 0 and subset_seed=1024, model seed=3407.
Set `--train_students 30 --num_epochs 3` for a fast smoke run. For full original
fold use `--train_students 0 --valid_students 0 --test_students 0`.
The script defaults to auto device; specify cuda to fail rather than silently
run CPU. GPU selection is the responsibility of the existing cluster allocation
(e.g. avoid unsupported Blackwell nodes in the older PyTorch environment).

The two models are same initialization, training pairs, response weighting,
support/query events, architecture (9 -> 512 -> 256 -> 1 positive-weight MLP),
calibration procedure, learning rate and validation-only early stopping.
Only Q differs: literal all nine ones vs the V3 real binary Q. The latter
activates confirmed positive labels only; unknown is temporarily inactive (0)
as a **conservative approximation, not confirmed absence**. Known/unknown
masks are retained in item_catalogue.jsonl.gz. No raw difficulty features enter
either network. Defaults stretch >=2, short duration =10, required minimum
position shift >=1 with four-fret window.

## Protocol

- Original selected students and ordering are reused, no cross-split student.
- Each raw play attempt is canonically decoded, V3 labelled and hashed against
  the original prepared context sequence, including responses. A mismatch aborts.
  Raw invalid gaps retain benchmark interactions but break skill transition
  continuity. Unsorted raw attempts are sorted by (day, session, part) with
  stable ties.
- Item = canonical previous/current six fields + raw adjacency flag, not the
  nine-bit Q pattern. One fixed Q/known mask per item; inconsistency aborts.
- Vocabulary fitted only on training students. Training compresses repeated
  user-item events into weighted fractional BCE targets (exact summed static
  Bernoulli log likelihood, no dropout).
- Validation and test students: support boundary nearest 30% of their events
  between **complete chronological (day, session) blocks**; individuals with
  no such boundary are explicitly excluded and audited. Both models use the
  same prefix/query partitions. Training students use all their interactions.
- At every validation epoch and the best checkpoint, freeze every shared model
  parameter. Initialize held-out user logits from the training-student mean;
  fit only that student's nine logits on known-ID support events using Adam
  (20 steps, lr=.05, L2=.001 to prior). Do not use any query response for
  calibration. Cold support items are excluded; no seen support means prior.
- For query item unseen in training, fixed mean training difficulty logits per
  active skill and mean discrimination logits are used, never learned from
  holdout responses. Overall/seen/unseen metrics reported separately.
- Checkpoint selection uses validation query AUC (negative BCE only if
  single-class), never test. The test is evaluated only at best checkpoint.
- This is an original-style static NeuralCDM adapted to held-out students,
  not the original paper's within-student split nor a sequential KT model.
  Skill dimensions with few or no positive exposures are not reliably identified.

## Outputs (examples/results/neural_cdm_b_...)

- protocol.json: exact fold, UID order, support boundary per student, exclusions,
  configuration, counts, and cold-start policy.
- item_catalogue.jsonl.gz: catalogue_id, training item_id (0 cold), canonical
  key, real Q and original known mask. No outcome rates.
- summary.csv: paired metrics and best epochs.
- Each arm: model.pt, history.csv, metrics.json, student_profiles.csv,
  item_difficulty.csv (inactive coordinates blank in Q model), skill_metrics.csv,
  valid_predictions.npz and test_predictions.npz.
- NPZ uid = zero-based index in protocol.splits[split]; event = zero-based
  canonical event index within student; cat = catalogue_id; seen, y, p. These
  permit exact suffix-query alignment with existing KT checkpoints later.
- Skill-wise results use factual V3 labels for both arms, not the All mask.

Unknown sensitivity, item cold-start alternatives, monotonic geometry priors,
and a multi-seed study are later experiments, not part of this paired baseline.

## Numerical stability hotfix

The wide positive-weight MLP uses centered neutral-state biases to avoid
initial sigmoid saturation, with the same monotonic architecture and
parameter counts. Weighted aggregate BCE is computed via explicit softplus;
gradients are clipped to norm 5 in training and calibration. Explicit CPU
to device conversion, first-real-batch NumPy cross-checks, finite-value
checks, and an empirical entropy lower bound stop impossible training
losses rather than reporting invalid AUC. Both arms use these same changes.

Before scanning the real corpus, check the installed device:

```bash
bash scripts/yousician_benchmark/neural_cdm_experiment_b.sh --device cuda --preflight_only
```

If that fails, run the same command with `--device cpu`. A pass does not
establish full GPU compatibility; the first real batch is checked as well.
Use a fresh output directory and train both arms from scratch.
