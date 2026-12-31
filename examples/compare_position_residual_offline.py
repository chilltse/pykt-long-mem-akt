from compare_part_position_history import normalize_full
"""CPU-only residual probe from the previous position-history NPZ files.

Run from examples/: python -u compare_position_residual_offline.py
Auto-selects the prior 853507-event experiment with raw AUC 0.84507565.
No checkpoint restoration, GPU inference or KT retraining.
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from datetime import datetime
from itertools import groupby
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Allow this file to live outside examples/ when invoked from examples/.
sys.path.insert(0, str(Path.cwd()))
from compare_part_position_history import (
    context_events, position_keys, record_order, stream_records,
    groups, design as old_design, metrics, write_csv,
)

NAMES = (
    "raw", "calibrated", "position_available_only", "position_last_only",
    "position_acc_only", "position_expected_acc", "position_residual_last",
    "position_residual_mean", "position_residual_decay",
    "position_acc_residual", "position_acc_expected",
)
RESIDUAL_NAMES = (
    "previous_residual", "mean_residual", "decayed_residual",
    "mean_expected_correctness",
)


def reconstruct(records, expected, p, original, half_life=7.,
                event_fn=context_events, key_fn=position_keys):
    """Exactly the same scope, ordering and tie policy as the prior probe."""
    p = np.asarray(p, dtype=float)
    original = np.asarray(original)
    if p.shape != (len(expected),) or original.shape != (len(expected), 6):
        raise ValueError("Input shape mismatch")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid cached correctness probabilities")
    out = np.full((len(expected), 4), np.nan)
    check = np.full((len(expected), 3), np.nan)
    check[:, 2] = 0
    totals, previous = {}, {}
    offset = 0
    for (day, _), tied in groupby(sorted(records, key=record_order),
                                   key=lambda r: (r["days_since_signup"], r.get("session_index", 0))):
        day = float(day)
        updates = defaultdict(list)
        for rec in tied:
            events = event_fn(rec)
            if not events:
                continue
            end = offset + len(events)
            if events != expected[offset:end]:
                raise ValueError(f"Raw/prepared mismatch at {offset}")
            full = normalize_full(rec.get("is_played_in_full"))
            if type(full) is bool:
                scope = (rec["exercise_id"], int(rec["exercise_part_index"]), full)
                keys = key_fn(rec, events)
                if len(keys) != len(events):
                    raise ValueError("Position key length mismatch")
                observed = {}
                for j, (k, event) in enumerate(zip(keys, events)):
                    if k is None:
                        continue
                    if k in observed:
                        raise ValueError("Duplicated position within attempt")
                    i = offset + j
                    y = event[-1]
                    if y not in (0, 1):
                        raise ValueError("Expected binary labels")
                    q = p[i]
                    residual = y - q
                    prior = previous.get(scope, {}).get(k)
                    if prior is not None:
                        check[i, 0], out[i, 0] = prior
                    stats = totals.get((scope, k))
                    if stats is not None:
                        sy, sp, n, wr, w, last_day = stats
                        check[i, 1:] = sy / n, n
                        out[i, 1] = (sy - sp) / n
                        out[i, 2] = wr / w
                        out[i, 3] = sp / n
                    observed[k] = (y, residual, q)
                updates[scope].append(observed)
            offset = end
        # Commit only after the whole tied group; never leak across tied attempts.
        for scope, attempts in updates.items():
            previous[scope] = ({k: (y, r) for k, (y, r, q) in attempts[0].items()}
                               if len(attempts) == 1 else {})
            for attempt in attempts:
                for k, (y, r, q) in attempt.items():
                    key = (scope, k)
                    sy, sp, n, wr, w, last_day = totals.get(key, (0, 0., 0, 0., 0., day))
                    d = 2.0 ** (-(day - last_day) / half_life)
                    totals[key] = (sy + y, sp + q, n + 1,
                                   d * wr + r, d * w + 1., day)
    if offset != len(expected):
        raise ValueError("Raw/prepared event count mismatch")
    np.testing.assert_allclose(check, original[:, 3:6], rtol=0, atol=1e-10,
                               equal_nan=True, err_msg="Original history alignment changed")
    has = check[:, 2] > 0
    np.testing.assert_allclose(out[has, 1], check[has, 1] - out[has, 3], atol=1e-10)
    return out


def find_previous(root):
    matches = []
    for f in root.rglob("probe_protocol.json"):
        d = f.parent
        if not all((d / n).is_file() for n in ("valid_predictions.npz", "test_predictions.npz", "comparison.csv")):
            continue
        with (d / "comparison.csv").open() as fp:
            for row in csv.DictReader(fp):
                if (row.get("model") == "raw" and row.get("group") == "overall"
                    and int(row["n"]) == 853507 and abs(float(row["auc"])-0.8450756539763534) < 1e-8):
                    matches.append(d)
                    break
    if not matches:
        raise SystemExit("No matching 853507-event prior probe found. Pass --previous_run results/YOUR_PREVIOUS_RESULT")
    matches.sort(key=lambda d: (d / "probe_protocol.json").stat().st_mtime, reverse=True)
    print("Matching prior runs:", *matches, sep="\n", flush=True)
    return matches[0]


def read_cached(d, split):
    with np.load(d / f"{split}_predictions.npz", allow_pickle=False) as z:
        y, p, f = (z[k] for k in ("y", "p", "part_features"))
    if y.ndim != 1 or p.shape != y.shape or f.shape != (len(y), 6):
        raise ValueError(f"{split}: expected original 6-column position history NPZ")
    return y, p, f


def load_features(d, raw_override, prepared_override, half_life):
    from pykt.benchmark.context_rgcn_data import read_selected_students
    meta = json.loads((d / "probe_protocol.json").read_text())
    protocol = meta["checkpoint_protocol"]
    splits = protocol["students"]
    if set(splits["valid"]) & set(splits["test"]):
        raise ValueError("Validation/test students overlap")
    if meta["students"] != splits:
        raise ValueError("Saved split metadata inconsistent")
    source = Path(prepared_override or protocol["source"])
    raw = Path(raw_override or meta["raw"])
    ids = splits["valid"] + splits["test"]
    expected = read_selected_students(source / "student_sequences.json", ids)
    cache = {s: read_cached(d, s) for s in ("valid", "test")}
    # Build per-student offsets using the original checkpoint student order.
    slices = {}
    for s, (y, p, f) in cache.items():
        off = 0
        for uid in splits[s]:
            end = off + len(expected[uid])
            labels = np.array([ev[-1] for ev in expected[uid]])
            if not np.array_equal(y[off:end], labels):
                raise ValueError(f"Cached labels do not match {s}/{uid}")
            slices[uid] = (s, slice(off, end))
            off = end
        if off != len(y) or off != protocol["events"][s]:
            raise ValueError(f"{s}: inconsistent event count")
    buckets = {uid: [] for uid in ids}
    print(f"Streaming raw dataset: {raw}", flush=True)
    for record in stream_records(raw):
        uid = str(record.get("user_id"))
        if uid in buckets and record.get("play_mode") == "play":
            buckets[uid].append(record)
    extra = {s: np.full((len(cache[s][0]), 4), np.nan) for s in cache}
    for i, uid in enumerate(ids, 1):
        s, sl = slices[uid]
        _, p, f = cache[s]
        extra[s][sl] = reconstruct(buckets.pop(uid), expected.pop(uid), p[sl], f[sl], half_life)
        if i % 10 == 0 or i == len(ids):
            print(f"Aligned {i}/{len(ids)} students", flush=True)
    return {s: (*cache[s], extra[s]) for s in cache}, meta


def design(p, f, x, name):
    if name in ("calibrated", "position_last_only", "position_acc_only"):
        return old_design(p, f, name)
    base = old_design(p, f, "position_acc_only" if name.startswith("position_acc_") else "calibrated")
    if name == "position_available_only":
        return np.column_stack([base, (f[:,5] == 0).astype(float)])
    k = {"position_expected_acc": 3, "position_residual_last": 0,
         "position_residual_mean": 1, "position_residual_decay": 2,
         "position_acc_residual": 1, "position_acc_expected": 3}[name]
    col = x[:, k]
    # Joint models already include the identical mean-history missingness mask.
    cols = [base, np.nan_to_num(col, nan=.5 if k == 3 else 0.)]
    if not name.startswith("position_acc_"):
        cols.append(np.isnan(col).astype(float))
    return np.column_stack(cols)


def evaluate(data, out):
    vy, vp, vf, vx = data["valid"]
    ty, tp, tf, tx = data["test"]
    if len(np.unique(vy)) != 2:
        raise ValueError("Validation must contain both classes")
    masks = groups(tf)
    rows, fits, predictions = [], {}, {}
    for name in NAMES:
        print("Evaluating", name, flush=True)
        if name == "raw":
            p = tp
        else:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
            model.fit(design(vp, vf, vx, name), vy)
            p = model.predict_proba(design(tp, tf, tx, name))[:, 1]
            fits[name] = dict(coef=model[-1].coef_.tolist(), intercept=model[-1].intercept_.tolist(),
                              scaler_mean=model[0].mean_.tolist(), scaler_scale=model[0].scale_.tolist())
        predictions[name] = p
        for g, mask in masks.items():
            rows.append(dict(model=name, group=g, **metrics(ty[mask], p[mask]),
                             coverage=float(mask.mean()),
                             actual_error_rate=float(1-ty[mask].mean()) if mask.any() else None))
    lookup = {(r["model"], r["group"]): r for r in rows}
    delta = []
    for name in NAMES:
        for baseline in ("calibrated", "position_acc_only"):
            if name == baseline:
                continue
            for g in masks:
                a, b = lookup[name,g], lookup[baseline,g]
                r = dict(model=name, baseline=baseline, group=g, n=a["n"])
                for m in ("auc", "error_pr_auc", "acc", "logloss"):
                    r["delta_"+m] = a[m]-b[m] if a[m] is not None and b[m] is not None else None
                delta.append(r)
    write_csv(out / "comparison.csv", rows)
    write_csv(out / "comparison_delta.csv", delta)
    for s, (y,p,f,x) in data.items():
        extra = {"pred_"+n: q for n,q in predictions.items()} if s == "test" else {}
        np.savez_compressed(out / f"{s}_predictions.npz", y=y, p=p,
                            part_features=f, residual_features=x, **extra)
    for r in rows:
        if r["group"] in ("overall", "position_history_available", "position_history_acc_0",
                          "position_history_acc_1", "position_history_2plus"):
            print(r, flush=True)
    return fits


def self_test():
    from compare_part_position_history import history_for_student
    def rec(t, ys, keys, full=False):
        return dict(days_since_signup=t, session_index=0, exercise_id="a",
                    exercise_part_index=0, is_played_in_full=full,
                    exit_status="succeeded", keys=keys,
                    events=[[[str(k)], str(k), y] for k,y in zip(keys,ys)])
    records = [rec(1,[0,1],[0,1]),rec(2,[1],[0]),rec(2,[0],[0]),
               rec(3,[1,1],[0,1]),rec(4,[1],[0],True)]
    ev = lambda r:r["events"]
    keys = lambda r,e:r["keys"]
    expected = [e for r in records for e in ev(r)]
    p = np.array([.3,.9,.8,.6,.7,.7,.4])
    f = history_for_student(records,expected,ev,keys)
    x = reconstruct(records,expected,p,f,event_fn=ev,key_fn=keys)
    np.testing.assert_allclose(x[2],[-.3,-.3,-.3,.3])
    np.testing.assert_allclose(x[3],x[2])
    assert np.isnan(x[4,0])
    np.testing.assert_allclose(x[4,1],(-.3+.2-.6)/3)
    assert np.isnan(x[5,0]) and abs(x[5,1]-.1)<1e-10
    assert np.isnan(x[6]).all()
    p2=p.copy(); p2[4:]=.99
    np.testing.assert_allclose(x,reconstruct(records,expected,p2,f,event_fn=ev,key_fn=keys),equal_nan=True)
    for n in NAMES[1:]:
        assert np.isfinite(design(p,f,x,n)).all()
    print("PASS: strict ties, scope isolation, truncated history, residual identity, no current/future probability leakage, all design matrices")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--previous_run", type=Path)
    ap.add_argument("--output_dir", type=Path)
    ap.add_argument("--raw_file", type=Path)
    ap.add_argument("--prepared_dir", type=Path)
    ap.add_argument("--half_life_days", type=float, default=7.)
    ap.add_argument("--self_test", action="store_true")
    a = ap.parse_args()
    self_test()
    if a.self_test:
        return
    if not math.isfinite(a.half_life_days) or a.half_life_days <= 0:
        ap.error("half-life must be positive")
    d = a.previous_run or find_previous(Path("results"))
    out = a.output_dir or Path("results") / ("position_residual_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    print("Previous run:", d.resolve(), "\nOutput:", out.resolve(), flush=True)
    data, meta = load_features(d, a.raw_file, a.prepared_dir, a.half_life_days)
    out.mkdir(parents=True, exist_ok=False)
    fits = evaluate(data, out)
    (out/"residual_protocol.json").write_text(json.dumps(dict(
        previous_run=str(d.resolve()), previous_protocol=meta, half_life_days=a.half_life_days,
        history_policy="strictly earlier same score-position, same source scope and tie handling",
        decay_policy="exponential age relative to latest matched day; no current outcome",
        residual_features=RESIDUAL_NAMES, calibration_split="valid", evaluation_split="test",
        raw_override=str(a.raw_file) if a.raw_file else None,
        prepared_override=str(a.prepared_dir) if a.prepared_dir else None,
        coefficients=fits), indent=2, allow_nan=False))
    print("Results:",out/"comparison.csv",out/"comparison_delta.csv",flush=True)


if __name__ == "__main__":
    main()
