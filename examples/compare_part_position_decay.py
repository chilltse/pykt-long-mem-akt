"""Frozen RGCN-KT + learned local occurrence-distance decay; no curve features.
Run from examples/. Optionally reuse valid/test predictions from the prior
compare_part_position_history.py experiment to avoid GPU replay.
"""
import argparse
import csv
import json
import math
from array import array
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from compare_part_history import (
    ROOT, VARIANTS, stream_records, record_order, context_events, metrics,
    checkpoint_predictions,
)
from compare_part_position_history import position_keys

NAMES = ("raw", "local_last", "local_mean", "local_decay_learned")


def normalize_full(value):
    if type(value) is bool:
        return value
    if isinstance(value, str):
        return {"t": True, "f": False}.get(value.lower().strip())
    return None


def keys_for_record(rec, events):
    # Normalize the real Yousician t/f strings before invoking the original
    # strict raw-index + prefix-hash extractor.
    return position_keys(dict(rec, is_played_in_full=normalize_full(
        rec.get("is_played_in_full"))), events)


def student_history(records, expected, event_fn=context_events, key_fn=keys_for_record):
    """Store ragged histories; same timestamp/session is strictly simultaneous.
    Distance = number of strictly later matched observations at this position.
    Tied historic observations share a distance (no arbitrary ordering).
    No curve-level predictors are produced; repeat_part is diagnostic only.
    """
    records = sorted(records, key=record_order)
    owner, distance, response = array("q"), array("q"), array("b")
    repeat_part = np.zeros(len(expected), dtype=bool)
    totals = defaultdict(list)
    seen_parts = set()
    offset = 0
    for _, tied in groupby(records, key=lambda r: (r["days_since_signup"], r.get("session_index", 0))):
        updates = defaultdict(list)
        part_updates = set()
        for rec in tied:
            events = event_fn(rec)
            if not events:
                continue
            end = offset + len(events)
            if events != expected[offset:end]:
                raise ValueError(f"Raw/prepared alignment mismatch at {offset}")
            part = (rec["exercise_id"], int(rec["exercise_part_index"]))
            repeat_part[offset:end] = part in seen_parts
            part_updates.add(part)
            full = normalize_full(rec.get("is_played_in_full"))
            if full is not None:
                scope = (*part, full)
                keys = key_fn(rec, events)
                if len(keys) != len(events):
                    raise ValueError("Position-key length mismatch")
                seen = set()
                for j, (k, event) in enumerate(zip(keys, events)):
                    if k is None:
                        continue
                    if k in seen:
                        raise ValueError("Duplicate raw position in attempt")
                    seen.add(k)
                    label = event[-1]
                    if label not in (0, 1):
                        raise ValueError("Non-binary event response")
                    sk = (scope, k)
                    d = 0
                    for batch in reversed(totals.get(sk, ())):
                        n = len(batch)
                        owner.extend([offset+j]*n)
                        distance.extend([d]*n)
                        response.extend(batch)
                        d += n
                    updates[sk].append(int(label))
            offset = end
        seen_parts.update(part_updates)
        for k, values in updates.items():
            totals[k].append(tuple(values))
    if offset != len(expected):
        raise ValueError(f"Event count mismatch: {offset} != {len(expected)}")
    return (np.asarray(owner, dtype=np.int64), np.asarray(distance, dtype=np.int64),
            np.asarray(response, dtype=np.float64), repeat_part)


class History:
    def __init__(self, owner, distance, response, repeat_part):
        self.owner = owner
        self.d = distance.astype(np.float64)
        self.r = response
        self.repeat = repeat_part
        self.n = len(repeat_part)
        self.count = self.sum(np.ones_like(response))
        self.available = self.count > 0
        self.mean = self.sum(response) / np.maximum(self.count, 1)
        last = self.d == 0
        self.last_count = self.sum(last.astype(float))
        self.last = self.sum(last * response) / np.maximum(self.last_count, 1)

    def sum(self, v):
        return np.bincount(self.owner, weights=v, minlength=self.n)

    def decay(self, lam):
        w = np.exp(-lam * self.d)
        den = np.maximum(self.sum(w), 1e-100)
        h = self.sum(w * self.r) / den
        # derivative of exponentially normalized historical correctness
        dh = (h*self.sum(w*self.d) - self.sum(w*self.d*self.r)) / den
        return h, dh

    def groups(self):
        a = self.available
        return {
            "overall": np.ones(self.n, dtype=bool),
            "first_part": ~self.repeat,
            "repeat_part": self.repeat,
            "position_history_available": a,
            "position_history_unavailable": ~a,
            "repeat_part_position_unavailable": self.repeat & ~a,
            "position_previous_wrong": a & (self.last == 0),
            "position_previous_correct": a & (self.last == 1),
            "position_previous_mixed_tie": a & (self.last > 0) & (self.last < 1),
            "position_history_1": self.count == 1,
            "position_history_2plus": self.count >= 2,
            "position_history_acc_0": a & (self.mean == 0),
            "position_history_acc_mixed": a & (self.mean > 0) & (self.mean < 1),
            "position_history_acc_1": a & (self.mean == 1),
        }


def combine(histories, ids):
    arrays = [[], [], [], []]
    offset = 0
    for uid in ids:
        o, d, r, repeat = histories[uid]
        for dest, value in zip(arrays, (o+offset, d, r, repeat)):
            dest.append(value)
        offset += len(repeat)
    return History(*(np.concatenate(a) for a in arrays))


def logits(p):
    p = np.clip(p.astype(np.float64), 1e-7, 1-1e-7)
    return np.log(p) - np.log1p(-p)


def fit(y, p, hist, prior, name):
    if name == "raw":
        return {}
    a = hist.available
    if not a.any():
        raise ValueError("No position history in calibration split")
    yy, base = y[a], logits(p)[a]
    if len(np.unique(yy)) != 2:
        raise ValueError("History-available calibration group needs both classes")
    if name == "local_decay_learned" and not (a & (hist.mean > 0) & (hist.mean < 1) & (hist.count >= 2)).any():
        raise ValueError("No mixed multi-observation histories to learn decay")
    learned = name == "local_decay_learned"

    def objective(x):
        beta = x[0]
        if learned:
            theta = x[1]
            lam = np.logaddexp(0., theta)
            h, dh = hist.decay(lam)
        else:
            h = hist.last if name == "local_last" else hist.mean
        z = h[a] - prior
        logit = base + beta*z
        loss = np.mean(np.logaddexp(0., logit) - yy*logit)
        err = expit(logit)-yy
        grad = [np.mean(err*z)]
        if learned:
            grad.append(np.mean(err*beta*dh[a])*expit(theta))
        return loss, np.asarray(grad)

    starts = [[1., theta] for theta in (-5., -1., 1., 4.)] if learned else [[1.]]
    bounds = [(-30., 30.), (-12., 12.)] if learned else [(-30., 30.)]
    results = [minimize(objective, x, jac=True, method="L-BFGS-B", bounds=bounds,
                        options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 300})
               for x in starts]
    okay = [r for r in results if r.success and np.isfinite(r.fun)]
    if not okay:
        raise RuntimeError(f"Optimization failed for {name}: {[str(r.message) for r in results]}")
    best = min(okay, key=lambda r: r.fun)
    out = {"beta": float(best.x[0]), "valid_covered_logloss": float(best.fun),
           "optimizer": str(best.message), "at_parameter_bound": bool(any(
               min(abs(v-lo), abs(v-hi)) < 1e-5 for v, (lo, hi) in zip(best.x, bounds)))}
    if learned:
        theta = float(best.x[1])
        lam = float(np.logaddexp(0., theta))
        out.update(theta=theta, lambda_learned=lam, half_life_attempts=math.log(2)/lam)
    return out


def predict(p, hist, prior, name, fitted):
    # Exact fallback: copy raw dtype and assign only covered predictions.
    out = p.astype(np.float64, copy=True)
    if name == "raw":
        return out
    a = hist.available
    if name == "local_last":
        h = hist.last
    elif name == "local_mean":
        h = hist.mean
    else:
        h = hist.decay(fitted["lambda_learned"])[0]
    out[a] = expit(logits(p)[a] + fitted["beta"]*(h[a]-prior))
    if not np.array_equal(out[~a], p[~a]):
        raise AssertionError("No-history predictions changed")
    return out


def load_history(raw_path, expected):
    buckets = {uid: [] for uid in expected}
    for rec in stream_records(raw_path):
        uid = str(rec.get("user_id"))
        if uid in buckets and rec.get("play_mode") == "play":
            buckets[uid].append(rec)
    histories = {}
    for uid, records in buckets.items():
        h = student_history(records, expected[uid])
        histories[uid] = h
        print(f"Aligned {uid}: events={len(expected[uid])}; covered={len(np.unique(h[0]))}; "
              f"history links={len(h[0])}", flush=True)
    return histories


def checked_predictions(a, protocol, expected):
    splits = protocol["students"]
    if a.predictions_dir:
        cache = a.predictions_dir
        meta = json.loads((cache/"probe_protocol.json").read_text())
        if (meta["checkpoint_protocol"] != protocol or meta["model"] != a.model
            or Path(meta["checkpoint_run"]).resolve() != a.checkpoint_run.resolve()
            or Path(meta["raw"]).resolve() != a.raw_file.resolve()):
            raise ValueError("Cached predictions protocol does not match this run")
        result = []
        for split in ("valid", "test"):
            with np.load(cache/f"{split}_predictions.npz", allow_pickle=False) as f:
                result.append((f["y"], f["p"]))
        print(f"Using cached raw checkpoint predictions: {cache}", flush=True)
    else:
        # Existing canonical checkpoint replay, without redundant curve extraction.
        data, replay_protocol = checkpoint_predictions(a.checkpoint_run, a.model, a.raw_file,
                                                       a.prepared_dir, a.require_cuda, raw_only=True)
        if replay_protocol != protocol:
            raise ValueError("Replay protocol mismatch")
        result = [(y, p) for y, p, _ in data]
    for split, (y,p) in zip(("valid","test"), result):
        labels = np.asarray([e[-1] for uid in splits[split] for e in expected[uid]])
        if (y.ndim != 1 or p.shape != y.shape or not np.array_equal(y, labels)
            or not np.all(np.isfinite(p)) or not np.all((p >= 0)&(p <= 1))):
            raise ValueError(f"{split}: cached/replayed prediction alignment mismatch")
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def self_test():
    def rec(t, responses, keys, full="f", part=0):
        return dict(days_since_signup=t, session_index=0, exercise_id="a",
                    exercise_part_index=part, is_played_in_full=full,
                    events=[[k, k, r] for k,r in zip(keys,responses)], keys=keys)
    records = [rec(1,[0,1],[0,1]), rec(2,[1],[0]), rec(2,[0],[0]),
               rec(3,[1,0],[0,1]), rec(4,[0],[0],full="t"),
               rec(5,[1],[0]), rec(6,[0],[99])]
    events = [e for r in records for e in r["events"]]
    h = student_history(records, events, lambda r:r["events"], lambda r,e:r["keys"])
    hist = History(*h)
    np.testing.assert_array_equal(hist.count, [0,0,1,1,3,1,0,4,0])
    np.testing.assert_allclose(hist.decay(0)[0], hist.mean)
    assert hist.last[4] == .5
    assert hist.decay(1)[0][4] > hist.mean[4]
    assert normalize_full("t") is True and normalize_full("f") is False
    # Analytic derivative vs finite differences.
    lam = .7
    v, dv = hist.decay(lam)
    np.testing.assert_allclose(dv, (hist.decay(lam+1e-5)[0]-hist.decay(lam-1e-5)[0])/2e-5,
                               atol=1e-9)
    y = np.array([e[-1] for e in events])
    p = np.linspace(.3,.8,len(y)).astype(np.float32)
    for name in NAMES:
        f = fit(y,p,hist,.7,name)
        q = predict(p,hist,.7,name,f)
        assert np.array_equal(q[~hist.available], p[~hist.available])
        assert np.isfinite(q).all()
    # Change a current response; its own feature must not change.
    changed = [dict(r) for r in records]
    changed[-1]["events"] = [[99,99,1]]
    expected2 = [e for r in changed for e in r["events"]]
    h2 = student_history(changed, expected2, lambda r:r["events"], lambda r,e:r["keys"])
    for x,z in zip(h,h2):
        np.testing.assert_array_equal(x,z)
    print("PASS: strict ties, scope, t/f, distance, derivative, fit, exact fallback, causality")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint_run", type=Path)
    p.add_argument("--model", choices=VARIANTS, default="rgcn_3_pre")
    p.add_argument("--raw_file", type=Path, default=ROOT/"data/yousician_full/yousician_ukulele.json")
    p.add_argument("--prepared_dir", type=Path)
    p.add_argument("--predictions_dir", type=Path, help="Previous position-probe output, use cached raw p")
    p.add_argument("--output_dir", type=Path, default=Path("results/part_position_decay"))
    p.add_argument("--require_cuda", action="store_true", help="Required only if replaying checkpoint")
    p.add_argument("--self_test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if not a.checkpoint_run:
        p.error("--checkpoint_run required")
    if a.output_dir.exists():
        p.error("Output directory exists; use a fresh path")
    from pykt.benchmark.context_rgcn_data import read_selected_students
    protocol = json.loads((a.checkpoint_run/"protocol.json").read_text())
    if protocol["args"]["dataset_name"] != "yousician_context":
        raise ValueError("Expected yousician_context checkpoint")
    splits = protocol["students"]
    sets = [set(splits[k]) for k in ("train","valid","test")]
    if any(not s for s in sets) or any(sets[i]&sets[j] for i in range(3) for j in range(i)):
        raise ValueError("Invalid student-disjoint split")
    source = Path(a.prepared_dir or protocol["source"])
    if a.predictions_dir and source.resolve() != Path(protocol["source"]).resolve():
        raise ValueError("Cached mode requires original prepared source")
    expected = read_selected_students(source/"student_sequences.json", splits["valid"]+splits["test"])
    training = read_selected_students(source/"student_sequences.json", splits["train"])
    prior = sum(e[-1] for events in training.values() for e in events) / sum(map(len,training.values()))
    del training
    for split in ("valid","test"):
        if sum(len(expected[u]) for u in splits[split]) != protocol["events"][split]:
            raise ValueError("Prepared event count mismatch")
    histories = load_history(a.raw_file, expected)
    vh, th = (combine(histories, splits[k]) for k in ("valid","test"))
    for split,h in (("valid",vh),("test",th)):
        if not h.available.any():
            raise ValueError(f"{split}: zero local history coverage")
        print(f"{split}: covered={h.available.sum()}/{h.n}; mixed={((h.mean>0)&(h.mean<1)).sum()}", flush=True)
    (vy,vp),(ty,tp) = checked_predictions(a,protocol,expected)
    rows, fitted, preds = [], {}, {}
    for name in NAMES:
        f = fit(vy,vp,vh,prior,name)
        fitted[name] = f
        q = predict(tp,th,prior,name,f)
        preds[name] = q
        for group, mask in th.groups().items():
            row = dict(model=name, group=group, **metrics(ty[mask],q[mask]),
                       coverage=float(mask.mean()),
                       actual_error_rate=float(1-ty[mask].mean()) if mask.any() else None)
            rows.append(row)
            if group in ("overall","position_history_available","position_history_2plus",
                         "position_history_acc_mixed","position_history_unavailable"):
                print(row, flush=True)
        print(name,f,flush=True)
    lookup = {(r["model"],r["group"]):r for r in rows}
    delta = []
    for name in NAMES[1:]:
        for baseline in (("raw","local_mean") if name=="local_decay_learned" else ("raw",)):
            for group in th.groups():
                r,b=lookup[name,group],lookup[baseline,group]
                d=dict(model=name,baseline=baseline,group=group,n=r["n"],coverage=r["coverage"],
                       actual_error_rate=r["actual_error_rate"])
                for k in ("auc","error_pr_auc","acc","logloss"):
                    d["delta_"+k] = r[k]-b[k] if r[k] is not None and b[k] is not None else None
                delta.append(d)
    a.output_dir.mkdir(parents=True,exist_ok=False)
    write_csv(a.output_dir/"comparison.csv",rows)
    write_csv(a.output_dir/"comparison_delta.csv",delta)
    np.savez_compressed(a.output_dir/"test_predictions.npz",y=ty,p=tp,
                        history_count=th.count,history_mean=th.mean,history_last=th.last,
                        history_decay=th.decay(fitted["local_decay_learned"]["lambda_learned"])[0],
                        **{"pred_"+k:v for k,v in preds.items()})
    (a.output_dir/"probe_protocol.json").write_text(json.dumps(
        dict(checkpoint_run=str(a.checkpoint_run.resolve()),model=a.model,
             raw=str(a.raw_file.resolve()),checkpoint_protocol=protocol,
             predictions_dir=str(a.predictions_dir.resolve()) if a.predictions_dir else None,
             prior=prior,prior_source="training-student event mean",fit_split="valid",test_split="test",
             distance="number of strictly later matched observations at same score position; tied observations equal distance",
             scope=["user_id","exercise_id","exercise_part_index","is_played_in_full"],
             local_last="latest matched timestamp group mean; not necessarily previous part attempt",
             fusion="raw logit + beta*(history-prior) only on matched positions; exact raw fallback",
             optimizer="float64 analytic-gradient L-BFGS-B; beta [-30,30], theta [-12,12]; validation only",
             curve_features=False,real_time_decay=False,parameters=fitted),indent=2,allow_nan=False))
    print("Results:",a.output_dir,flush=True)


if __name__ == "__main__":
    main()
