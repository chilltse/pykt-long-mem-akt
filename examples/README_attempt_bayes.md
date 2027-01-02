# Attempt-level Bayesian Q-DeepIRT (frozen checkpoint)

Run from the repository root using the existing pykt conda environment.
No training or changes to the trained checkpoint. The solver uses NumPy/SciPy
on CPU; --device cuda only accelerates the original DeepIRT baseline and item
difficulty extraction. The current checkpoint must be Q-DeepIRT (not NCD).

```bash
python examples/test_attempt_bayes.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u examples/compare_attempt_bayes.py \
  --run_dir examples/results/deepirt_skill_train640_fold0_seed3407_20270101T100729578310Z \
  --output_dir examples/results/attempt_bayes_valid_smoke \
  --split valid --device cpu --limit_students 2
```

Remove --limit_students for the full held-out split. Use a fresh output_dir.
Run full validation first, tune --prior_var, --process_var, --rho and
--fast_var on validation only, then run with --split test and the chosen
settings. The script loads protocol.json, the selected split and original
training vocabulary using the existing strict raw/prepared digest alignment.
Override --raw_file / --data_config / --chord_db if the paths have moved.
Raw scan still reconstructs the checkpoint's entire catalogue, including for
smoke runs. Use --tail_checks 0 to skip perturbation diagnostics if expensive.
No held-out model weight fitting. --maxiter defaults to 500; optimization
failure raises rather than silently accepting an unconverged solution.

## Comparators

- deepirt_online: original causal event-level Q-DeepIRT predictions.
- last, mean, ema: previous attempt's post-response last state, mean of
  pre-response states, and accumulated EMA of pre-response states, respectively.
  Their current attempt forecasts freeze the preceding estimate.
- mle: bounded fixed ability MLE, no regularizer; missing dimensions preserve
  their initialization and confounded dimensions need not be uniquely identified.
- map: bounded fixed ability MAP, preceding MAP with fixed covariance prior.
- bayes: bounded fixed ability MAP + full 9x9 local covariance propagation;
  next prior covariance = posterior + process_var * identity.
- fast_slow: same slow-state prior, joint MAP with scalar logit-offset AR(1)
  state, initialized each attempt with zero-mean Gaussian prior; marginal
  slow-state covariance uses the Schur complement of the joint Hessian.
- fast_slow_online: same pre-attempt slow point estimate, with a scalar causal
  online Laplace filter for fast state; not the retrospective smoothed state.

The Q head is exactly affine: bias + rasch_scale * sum(Q*(a-d))/sum(Q).
The solver preserves a in [0,1], verifies agreement with the checkpoint,
and exploits tridiagonal AR precision. The Gaussian covariance is a local,
untruncated approximation (especially questionable at active bounds).
The fast state is a statistical residual, not an identified fatigue measure;
process noise does not model positive learning gains. The online filter
uses a plug-in prior mean, not full marginal posterior prediction.

An attempt is one nonempty raw play record, even if stopped early. The first
event of every student is excluded from scoring as in the checkpoint, and
query support follows checkpoint boundaries; all preceding attempts warm the
tracker. Cold predictions use solely preceding attempts and the current score
features, not the current labels. Online vs cold are distinct protocols;
compare within protocol. New song means first raw song_id for that student;
missing song IDs are excluded from song subsets (exercise_id subsets are
reported separately, not treated as songs). No synthetic song boundaries.

Outputs:
- summary.csv: pooled AUC/ACC/BCE/Brier/error PR-AUC/ECE, song and exercise
  first/repeat subsets and skill subsets (multi-skill events overlap).
- calibration.csv: 10 reliability bins for each model/subset.
- attempt_profiles.csv: prior and posterior abilities, approximate skill SD,
  information diagonal/trace, inactive-skill drift, bound hits and fast RMS.
- tail_sensitivity.csv: paired same-attempt perturbation of the final onset
  labels (up to --tail_checks attempts), with actual flips and ability shifts.
  Perturbed runs do not update real state.
- protocol.json: inference configuration.

This is a diagnostic experiment, not yet evidence that the slow state is a
valid cognitive construct. The original item difficulties were jointly
trained with dynamic ability; freezing them for fixed-state inference may
cause distribution shift. Repeated/clustered observations may still violate
conditional independence. Check adaptation and new-song calibration before
adding skill-specific fast state or piece familiarity. No NCD nonlinear
solver or explicit learning/forgetting transition is included.
