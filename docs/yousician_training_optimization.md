# AKT training optimization

Training now supports explicit `--batch_size` in prepare (default 1), with
right padding and independent raw history replay. The collate scheduler permits
consecutive blocks of the same student in a batch: each block recomputes its own
history. This changes optimizer update timing; it does not share representations.
Validation and event export retain the unbatched path. Legacy loader callers
retain batch_size=None. Loss averages per-block BCE and divides summed difficulty
regularization by the number of nonempty blocks. Learning rate is unchanged.

Attention masks and distances use a bounded 16-entry cache keyed by shape,
device, dtype, window and mask mode. No persistent checkpoint keys are added.
Dense attention remains quadratic. set_seed preserves explicit CUDA debug flags
but no longer enables blocking. Epoch loss conversion happens once per epoch.

## HPC

Configure scripts/yousician_benchmark/cluster.env as before. Commit changes on
the HPC checkout before submission: the existing submitter requires a clean
tracked tree and creates an immutable checkout. No commits are made automatically.

```bash
BATCH_SIZE=8 bash scripts/yousician_benchmark/run_optimized_hpc.sh --dry-run
BATCH_SIZE=8 bash scripts/yousician_benchmark/run_optimized_hpc.sh
```

Each submission allocates a new run directory and keeps existing identity and
integrity checks. Both models receive identical batch settings.

## Verification and limitations

No standalone model training, smoke pipeline, or performance benchmark was run,
as requested. Tests include small model forward/backward fixtures. No measured
speedups or real-data metrics are available. P0 microbenchmark and phase timing,
full batch gradient equivalence/export coverage, and epoch throughput logging
remain outstanding. This is a partial implementation of the optimization plan.
