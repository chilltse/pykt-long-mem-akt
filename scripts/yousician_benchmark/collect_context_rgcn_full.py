"""Collect exactly two explicit array runs; keep per-seed results and sample SD."""
import argparse
import csv
import statistics
from pathlib import Path

BASES = ("rgcn_6", "rgcn_9", "rgcn_3_pre", "rgcn_3_pre_next", "rgcn_3_cur", "rgcn_3_next")
MODELS = [b + suffix for b in BASES for suffix in ("", "_noid", "_noid_nodrift")]
METRICS = ("valid_auc", "test_auc", "test_acc", "test_bce", "common_seen_auc",
           "common_unseen_auc", "common_novel_auc", "common_unknown_field_auc", "seconds")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job3407", required=True)
    p.add_argument("--job42", required=True)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--root", type=Path, default=Path("examples/results/context_rgcn_full"))
    args = p.parse_args()
    root = args.root / f"fold{args.fold}"
    rows, summary, missing = [], [], []
    for model in MODELS:
        pair = []
        for seed, job in ((3407,args.job3407),(42,args.job42)):
            path = root / f"seed{seed}" / f"job{job}" / model / "comparison.csv"
            if not path.is_file():
                missing.append(f"{seed}/{model}")
                continue
            with path.open() as f:
                records = list(csv.DictReader(f))
            if len(records) != 1 or records[0]["model"] != model:
                raise ValueError(f"Unexpected comparison format: {path}")
            rec = dict(seed=seed, job=job, **records[0])
            rows.append(rec)
            pair.append(rec)
        if not pair:
            continue
        info = dict(model=model, seeds_completed=len(pair))
        for key in METRICS:
            vals = [float(r[key]) for r in pair if r.get(key,"") != ""]
            info[key+"_mean"] = statistics.mean(vals) if vals else ""
            info[key+"_sd"] = statistics.stdev(vals) if len(vals)==2 else ""
        summary.append(info)
    if not rows:
        p.error("No completed tasks found")
    dest = root / f"summary_{args.job3407}_{args.job42}"
    dest.mkdir(exist_ok=False)
    for name, records in (("per_seed.csv",rows),("mean_sd.csv",summary)):
        with (dest/name).open("w",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(records[0]))
            w.writeheader(); w.writerows(records)
    print(f"{len(rows)}/36 completed; results: {dest}")
    if missing:
        print("Missing (not included in means):", ", ".join(missing))

if __name__ == "__main__":
    main()
