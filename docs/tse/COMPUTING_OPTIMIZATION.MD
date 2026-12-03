# Task: Optimize AKT-FMKC Computational Efficiency Without Changing Model Semantics

Repository: `chilltse/pykt-long-mem-akt`

Base branch: `feature/akt_aktfm_experiment`

Please inspect the current implementation, particularly:

- `pykt/models/akt_fmkc.py`
- `pykt/models/akt.py`
- `pykt/models/akt_cache.py`
- `scripts/yousician_benchmark/`
- The associated training runner, dataset, collator, evaluation pipeline and incremental inference implementation.

Create a separate feature branch named `feature/akt_fmkc_efficiency` from the current experiment branch.

## 1. Objective and constraints

The existing Yousician experiments show that AKT-FMKC consistently improves AUC while reducing model parameters by approximately 18–22% compared with AKT. However, its training wall-clock time is longer.

The objective is to reduce unnecessary computational overhead while preserving the existing model formulation.

Strict requirements:

- Do not modify the AKT backbone or prediction head.
- Do not change the mathematical formulation of AKT-FMKC.
- Do not introduce new trainable parameters.
- Do not change field_dim, d_model, dropout, learning rate, batch size, sequence length or other existing experimental hyperparameters.
- Do not change the training data, data splits, sampling order, loss function, regularization or checkpoint selection policy.
- Do not introduce field-pair interactions, KC-specific residuals or other architectural extensions.
- Preserve all existing drift modes: none, shared and response.
- Preserve padding, UNK, MISSING, loss_mask and incremental inference semantics.
- Do not overwrite existing experiment outputs.
- Retain backward compatibility with existing checkpoints, or provide an explicit and tested migration utility.

Implement and benchmark the following optimizations independently before combining them.

## 2. Optimization A: Eliminate unnecessary CPU–GPU synchronization

Inspect AKT-FMKC's forward(), encode_question() and encode_interaction() methods.

The current implementation contains GPU tensor-dependent Python conditions, including:

```python
if ((attrs[..., i] < 0) |
    (attrs[..., i] >= emb.num_embeddings)).any():
    raise ValueError("Field ID out of range")
```

Similar checks exist for pid ranges, response values, target validity and contiguous right padding.

These checks can force CPU–GPU synchronization when executed on CUDA tensors.

Implement the following:

1. Move static dataset validity checks to preprocessing, dataset construction or CPU-side collation, wherever appropriate.
2. Validate encoded field IDs, pid ranges, response values, padding structure and related invariants before GPU execution.
3. Introduce an explicit input validation policy, such as strict and trusted modes.
4. Keep strict validation available for debugging, external inputs and production inference.
5. Allow the validated training and evaluation pipeline to use a trusted fast path without repeated CUDA scalar synchronization.
6. Preserve inexpensive shape and dtype checks where appropriate.
7. Ensure trusted mode cannot silently bypass validation for unvalidated external inputs.

Also inspect the training runner for unnecessary per-step `.item()`, `.cpu()`, `.numpy()`, tensor-dependent Python conditions and `torch.cuda.synchronize()` calls.

Remove or defer unnecessary synchronization where this can be done without changing training semantics.

Do not remove error handling indiscriminately.

## 3. Optimization B: Fuse the four linear projection heads

The current response-drift implementation performs four independent projections:

```python
base_head(u)
question_drift_head(u)
wrong_drift_head(u)
correct_drift_head(u)
```

All heads use the same concatenated field representation.

Implement a fused projection:

```python
z = fused_head(u)

base, q_drift, wrong_drift, correct_drift = \
    z.chunk(4, dim=-1)
```

For response drift, the fused projection has output dimension `4 * d_model`.

For shared drift and none drift, use only the required output dimensions and preserve their original behavior.

Requirements:

- Preserve every original weight and bias.
- The fused head must contain persistent parameters.
- Do not concatenate the original weight matrices on every forward pass as the final optimized implementation.
- Ensure the trainable parameter count is exactly unchanged.
- Preserve the existing question and interaction calculations.
- Preserve incremental inference behavior.
- Avoid unnecessarily computing response drift projections during question-only inference if that makes incremental inference slower.

Provide checkpoint conversion utilities that concatenate and split the original head weights and biases correctly.

If optimizer checkpoint migration is supported, migrate the corresponding optimizer state tensors as well. Otherwise, explicitly document the restriction and do not silently discard optimizer state during resume.

Test migration in both directions.

## 4. Optimization C: Vocabulary-level preprojection

The current field encoder uses:

```python
u = torch.cat([
    emb(attrs[..., i])
    for i, emb in enumerate(self.field_embeddings)
], dim=-1)

z = fused_head(u)
```

Since all projection heads are linear, the operation can be rewritten exactly as:

\[
W[e_1;\ldots;e_F]+b
=
\sum_{i=1}^{F}W_i e_i+b.
\]

Instead of projecting every event separately, project each field vocabulary first:

\[
T_i=E_iW_i^\top
\]

Then retrieve the projected field vectors:

\[
z(x)=b+\sum_{i=1}^{F}T_i[x_i].
\]

Implement this as an alternative encoder backend named `vocab_projected`.

Requirements:

- Preserve the original factorized trainable field embeddings and projection weights.
- Do not replace them with independently trainable projected embedding tables.
- Recompute projected vocabulary tables using the current model parameters during training.
- Preserve the complete autograd graph.
- Never detach projected tables during training.
- Never reuse stale projected tables after optimizer updates.
- Add the projection bias exactly once, not once per field.
- Preserve padding_idx gradient semantics, including the behavior of the original padding embedding row.
- Preserve correct gradients for field embeddings, projection weights and projection biases.
- Preserve all response-dependent drift calculations.
- Avoid unnecessary large intermediate tensors.
- Consider accumulating projected field contributions instead of materializing all field contributions simultaneously.
- Support all three drift modes.

For inference, investigate optional projected-vocabulary caching under fixed model parameters.

If implemented, ensure cache validity is tied to model weights, model version, device and dtype. Invalidate cached projections after checkpoint loading, parameter updates or relevant device/dtype changes.

If safe invalidation cannot be guaranteed, keep inference caching disabled by default.

The expected benefit is reducing repeated dense matrix multiplications for frequently repeated categorical field values.

For illustration, with batch size 8, sequence length 128, four fields, field_dim 32, d_model 256 and a total field vocabulary size of approximately 350:

- Original projection: approximately 134.22 million MACs per full batch.
- Vocabulary projection: approximately 11.47 million MACs for vocabulary matrix multiplication.

These figures exclude lookup, accumulation, backward propagation and the AKT backbone. Do not present the theoretical reduction as an end-to-end speedup.

## 5. Additional low-risk efficiency audit

Inspect the implementation for:

- Repeated tensor allocations.
- Redundant mask construction.
- Unnecessary tensor concatenation.
- Repeated dtype or device conversions.
- Redundant projection computations.
- Avoidable GPU-to-CPU transfers.
- DataLoader bottlenecks.
- Excessive per-step logging.
- Redundant inference cache validation.
- Unnecessary computation over padded positions.

Only apply changes that preserve the original semantics and demonstrate measurable benefits.

Do not introduce mixed precision, torch.compile, larger batch sizes or optimizer changes into the default experiment configuration in this task.

These may be evaluated separately as optional performance experiments.

## 6. Implementation variants

Support a reproducible comparison of the following configurations:

| Variant | Description |
|---|---|
| AKT | Original unchanged baseline |
| FMKC-Original | Existing AKT-FMKC implementation |
| FMKC-NoSync | Trusted input fast path |
| FMKC-Fused | Fused linear projection with trusted input fast path |
| FMKC-VocabProjected | Vocabulary-level projection with trusted input fast path |
| FMKC-Optimized | Best validated combination of optimizations |

Use clear configuration flags rather than maintaining multiple inconsistent copies of the model.

Keep the legacy implementation available as a correctness reference.

Do not assume that vocabulary-level projection is faster in practice. Select the final optimized implementation based on measured performance.

## 7. Numerical and functional equivalence tests

Before benchmarking, initialize the original and optimized models with identical parameters.

Use deterministic inputs and disable dropout for direct equivalence testing.

Compare:

- Base KC embeddings.
- Question embeddings.
- Interaction embeddings.
- Model predictions.
- Regularization loss.
- BCE loss.
- Parameter gradients.
- Parameters after an identical optimizer step.
- Parameter counts.

Use appropriate numerical tolerances for FP32 and report both maximum absolute and relative differences.

Test the following cases:

- All three drift modes.
- Variable batch sizes and sequence lengths.
- Repeated and unique field combinations.
- PAD, UNK and MISSING values.
- Right-padded sequences.
- All-padding edge cases where supported by the original model.
- Both response values.
- Different loss masks.
- Invalid input rejection in strict mode.
- Existing checkpoint loading.
- Full-sequence versus incremental inference consistency.
- predict_next() and observe() behavior.

Add tests verifying that vocabulary projection remains correct after an optimizer update and does not reuse stale tables.

For training-mode comparisons involving dropout, control RNG state appropriately.

Do not require bitwise equality when floating-point accumulation order changes, but investigate any unexplained numerical differences.

All correctness tests must pass before the implementation is considered eligible for performance comparison.

## 8. Dedicated GPU performance benchmark

Create a standalone benchmark script, for example:

`scripts/yousician_benchmark/benchmark_fmkc_efficiency.py`

Reuse the actual Yousician data format and production training path where possible.

Compare AKT and all FMKC variants under identical conditions:

- Same physical GPU.
- Same input batches and batch order.
- Same initial parameters for equivalent FMKC variants.
- Same precision.
- Batch size 8.
- Sequence length 128.
- d_model 256.
- field_dim 32.
- Four transformer blocks.
- Eight attention heads.

Use fixed warm-up steps, followed by approximately 200–500 measured steps. Repeat each benchmark at least three times.

Use CUDA events and appropriate synchronization at measurement boundaries. Avoid artificial synchronization inside the normal training loop.

Measure both steady-state GPU computation and realistic end-to-end throughput.

Report:

- Forward latency.
- Backward latency.
- Optimizer step latency.
- End-to-end training step latency.
- Mean, median and P95 latency.
- Supervised events per second.
- Total processed events per second.
- Validation throughput.
- Full-sequence inference throughput.
- Incremental prediction and observation latency.
- Peak allocated and reserved GPU memory.
- Model parameter count.
- GPU model and software environment.

Use PyTorch Profiler in separate profiling runs to identify:

- CUDA synchronization.
- Embedding lookup operations.
- Matrix multiplication.
- Kernel launches.
- Concatenation and tensor copying.
- Data transfer.
- CPU and GPU execution bottlenecks.

Exclude profiling and warm-up overhead from reported steady-state throughput.

Test field_dim values 32, 64 and 128 in the microbenchmark to understand how each backend scales with embedding dimensions. Do not change field_dim in the existing full training experiment.

## 9. Short end-to-end Yousician experiment

After correctness and microbenchmark validation, provide an optional short end-to-end training comparison using:

- Yousician dataset.
- Fold 0.
- Seed 3407.
- 240 training students.
- Existing validation and test splits.
- Batch size 8.
- Identical original training configuration.

Compare FMKC-Original against FMKC-Optimized using identical initial model parameters and data order.

Allow a configurable short run of approximately 2–3 epochs to verify real training throughput and numerical behavior.

Report:

- Training loss.
- Validation AUC.
- Validation ACC.
- Validation LogLoss.
- Training time per epoch.
- Validation time per epoch.
- Peak GPU memory.
- Supervised events per second.

This short run is a sanity check, not evidence of full-training statistical equivalence.

Do not automatically launch expensive full-scale HPC jobs. Provide commands for running them after review.

## 10. Integration with the existing HPC experiment

Inspect:

`scripts/yousician_benchmark/run_optimized_hpc.sh`

Add backward-compatible configuration switches for selecting the FMKC backend and validation policy.

For example:

```bash
BATCH_SIZE=8 \
FMKC_ENCODER_BACKEND=vocab_projected \
FMKC_INPUT_VALIDATION=trusted \
bash scripts/yousician_benchmark/run_optimized_hpc.sh
```

Adapt these names to the existing configuration system rather than introducing conflicting configuration mechanisms.

The selected configuration must be saved in experiment metadata.

Preserve the current benchmark output directory structure. Optimized runs must use new run IDs and must not overwrite existing multi-seed results.

## 11. Benchmark artifacts

Save lightweight performance artifacts, including:

```text
efficiency_benchmark/
    benchmark_config.json
    environment.json
    equivalence_results.json
    parameter_counts.json
    latency_metrics.csv
    throughput_metrics.csv
    memory_metrics.csv
    profiler_summary.csv
    efficiency_summary.md
```

Optionally save full profiler traces separately.

Include a command for exporting only the lightweight metrics and summary files without model checkpoints, datasets or large profiler traces.

## 12. Final report

After implementation, provide a detailed report covering:

1. Files modified and added.
2. Original computational bottlenecks identified.
3. Optimizations implemented.
4. Mathematical equivalence of each optimization.
5. Checkpoint compatibility and migration.
6. Correctness test results.
7. Parameter count comparison.
8. Measured performance improvement.
9. GPU memory changes.
10. Any optimization that failed to improve performance.
11. Remaining limitations.
12. Exact commands for running the benchmark and HPC experiment.

Clearly distinguish theoretical computational savings from measured wall-clock improvements.

If a CUDA GPU is unavailable, complete the implementation and CPU correctness tests, provide executable GPU benchmark commands, and explicitly state that GPU performance remains unverified.

Do not fabricate benchmark results.

Prioritize correctness, maintainability and measurable computational improvements over unnecessary code complexity.