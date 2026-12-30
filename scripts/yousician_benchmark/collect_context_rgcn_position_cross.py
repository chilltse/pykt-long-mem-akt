"""Collect two-seed crossed checkpoint x position correction results."""
import argparse
import csv
import statistics
from pathlib import Path

MODELS = ("rgcn_3_pre_next_noid", "rgcn_3_pre_next", "rgcn_3_pre")
SEEDS = (3407, 42)
METRICS = ("auc", "error_pr_auc", "acc", "logloss")

def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", required=True, help="Position correction array ID")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--root", type=Path, default=Path("examples/results/context_rgcn_position_cross"))
    a = p.parse_args()
    root = a.root / f"fold{a.fold}"
    per_seed, missing, groups = [], [], {}
    for seed in SEEDS:
        for model in MODELS:
            path = root / f"seed{seed}" / f"job{a.job}" / model / "comparison.csv"
            if not path.is_file():
                missing.append(f"{seed}/{model}")
                continue
            with path.open() as f:
                rows = list(csv.DictReader(f))
            by_key = {(r["model"], r["group"]): r for r in rows}
            if len(rows) != len(by_key):
                raise ValueError(f"Duplicate correction/group in {path}")
            for r in rows:
                raw = by_key["raw", r["group"]]
                # Same seed+group must represent the same student events.
                key = seed, r["group"]
                fingerprint = tuple(raw[k] for k in ("n","coverage","actual_error_rate"))
                if key in groups and fingerprint != groups[key]:
                    raise ValueError(f"Group population differs across models: {key}")
                groups[key] = fingerprint
                rec = dict(seed=seed, kt_model=model, correction=r["model"], group=r["group"],
                           n=r["n"], coverage=r["coverage"])
                for k in METRICS:
                    rec[k] = float(r[k]) if r[k] else None
                    rec["delta_"+k] = (float(r[k])-float(raw[k]) if r[k] and raw[k] else None)
                per_seed.append(rec)
    if not per_seed:
        p.error("No completed position-correction runs")
    grouped = {}
    for r in per_seed:
        grouped.setdefault((r["kt_model"],r["correction"],r["group"]), []).append(r)
    summary = []
    for (model, correction, group), rows in grouped.items():
        row = dict(kt_model=model, correction=correction, group=group, seeds_completed=len(rows))
        for k in (*METRICS, *("delta_"+k for k in METRICS)):
            vals = [r[k] for r in rows if r[k] is not None]
            row[k+"_mean"] = statistics.mean(vals) if vals else None
            row[k+"_sd"] = statistics.stdev(vals) if len(vals) > 1 else None
        summary.append(row)
    out = root / f"summary_{a.job}"
    out.mkdir(exist_ok=False)
    write(out/"per_seed.csv", per_seed)
    write(out/"mean_sd.csv", summary)
    print(f"Completed checkpoint probes: {6-len(missing)}/6; output={out}")
    if missing:
        print("Missing:", ", ".join(missing))

if __name__ == "__main__":
    main()
