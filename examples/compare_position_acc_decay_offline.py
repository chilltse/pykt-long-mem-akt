"""Offline ACC-decay ablation. Run from examples/; CPU only.
Uses original position-history cache and raw data, never restores a checkpoint.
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


# Each candidate uses the same predictor and missingness mask as acc_only.
DAYS = (1., 3., 7., 14., 30., 90.)
STEPS = (1., 3., 7.)
CANDIDATES = tuple(("days", h) for h in DAYS) + tuple(("matched_groups", h) for h in STEPS)
DAY_L = np.log(2.) / np.array(DAYS)
STEP_D = np.exp(-np.log(2.) / np.array(STEPS))


def reconstruct(records, expected, p, original, event_fn=context_events, key_fn=position_keys):
    """Reproduce the old position scope, ordering and ties exactly.
    Each matched tie-group updates a position together; no within-group leakage.
    Normalized daily decay uses days_since_signup, not fabricated timestamps.
    Step decay counts earlier *matched* chronological groups for that position.
    """
    p, original = np.asarray(p), np.asarray(original)
    if p.shape != (len(expected),) or original.shape != (len(expected), 6):
        raise ValueError("Input shape mismatch")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid cached probabilities")
    out = np.full((len(expected), len(CANDIDATES)), np.nan)
    check = np.full((len(expected), 3), np.nan)
    check[:, 2] = 0
    totals, previous = {}, {}
    offset = 0
    for (day, _), tied in groupby(sorted(records, key=record_order),
                key=lambda r: (r["days_since_signup"], r.get("session_index", 0))):
        day = float(day)
        if not math.isfinite(day):
            raise ValueError("Unknown or invalid days_since_signup")
        updates = defaultdict(list)
        for rec in tied:
            events = event_fn(rec)
            if not events:
                continue
            end = offset + len(events)
            if events != expected[offset:end]:
                raise ValueError(f"Raw/prepared mismatch at {offset}")
            # EXACT field, no is_play_full alias, no bool() coercion.
            full = rec.get("is_played_in_full")
            if isinstance(full, str):
                full = {"t": True, "f": False}.get(full)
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
                    i, y = offset+j, event[-1]
                    if y not in (0, 1):
                        raise ValueError("Expected binary labels")
                    prior = previous.get(scope, {}).get(k)
                    if prior is not None:
                        check[i, 0] = prior
                    stats = totals.get((scope,k))
                    if stats is not None:
                        sy,n,weighted,weight,last_day = stats
                        check[i, 1:] = sy/n,n
                        # A common factor for query day cancels in normalized weights.
                        out[i] = np.clip(weighted/weight, 0., 1.)
                    observed[k] = y
                updates[scope].append(observed)
            offset = end
        for scope, attempts in updates.items():
            previous[scope] = attempts[0] if len(attempts) == 1 else {}
            by_key = defaultdict(lambda: [0,0])
            for attempt in attempts:
                for k,y in attempt.items():
                    by_key[k][0] += y
                    by_key[k][1] += 1
            for k, (ys, ns) in by_key.items():
                key = (scope,k)
                sy,n,weighted,weight,last_day = totals.get(
                    key,(0,0,np.zeros(len(CANDIDATES)),np.zeros(len(CANDIDATES)),day))
                if day < last_day:
                    raise ValueError("Non-monotone history day")
                d = np.concatenate((np.exp(-DAY_L*(day-last_day)), STEP_D))
                totals[key] = sy+ys,n+ns,d*weighted+ys,d*weight+ns,day
    if offset != len(expected):
        raise ValueError("Raw/prepared event count mismatch")
    np.testing.assert_allclose(check, original[:,3:6], rtol=0, atol=1e-10,
                               equal_nan=True, err_msg="Original history alignment changed")
    has = check[:,2] > 0
    if not np.array_equal(np.isfinite(out), np.broadcast_to(has[:,None],out.shape)):
        raise ValueError("Decay availability differs from original cache")
    # A single historical label, or all identical labels, cannot change under decay.
    uniform = has & ((check[:,1] == 0) | (check[:,1] == 1))
    np.testing.assert_allclose(out[uniform], np.broadcast_to(check[uniform,1,None],out[uniform].shape),
                               atol=1e-10)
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


def load_features(d, raw_override, prepared_override):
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
    extra = {s: np.full((len(cache[s][0]), len(CANDIDATES)), np.nan) for s in cache}
    for i, uid in enumerate(ids, 1):
        s, sl = slices[uid]
        _, p, f = cache[s]
        extra[s][sl] = reconstruct(buckets.pop(uid), expected.pop(uid), p[sl], f[sl])
        if i % 10 == 0 or i == len(ids):
            print(f"Aligned {i}/{len(ids)} students", flush=True)
    valid_slices = [slices[uid][1] for uid in splits['valid']]
    return {s: (*cache[s], extra[s]) for s in cache}, meta, valid_slices



def design(p,f,x,k):
    if k is None:
        return old_design(p,f,"position_acc_only")
    altered = f.copy()
    altered[:,4] = x[:,k]
    return old_design(p,altered,"position_acc_only")


def fit_model(x,y):
    if len(np.unique(y)) != 2:
        raise ValueError("Calibration subset must have both classes")
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0,max_iter=1000)).fit(x,y)


def select_half_life(vy,vp,vf,vx,valid_slices):
    """Student-disjoint holdout inside validation; never consult test data.
    Include no decay as a candidate, so a forced decay is not necessary.
    """
    rng = np.random.default_rng(3407)
    if len(valid_slices) < 4:
        raise ValueError("Need at least four validation students for selection")
    ids = rng.permutation(len(valid_slices))
    hold = np.zeros(len(vy),bool)
    for j in ids[:max(1,len(ids)//4)]:
        hold[valid_slices[j]] = True
    if not hold.any() or hold.all():
        raise ValueError("Empty validation calibration or selection subset")
    rows = []
    for k in (None,*range(len(CANDIDATES))):
        x = design(vp,vf,vx,k)
        p = fit_model(x[~hold],vy[~hold]).predict_proba(x[hold])[:,1]
        m = metrics(vy[hold],p)
        kind,h = ("none",None) if k is None else CANDIDATES[k]
        rows.append(dict(index=k,kind=kind,half_life=h,**m))
        print("Selection",rows[-1],flush=True)
    winners = {}
    for kind in ("days","matched_groups"):
        chosen = min((r for r in rows if r["kind"] in ("none",kind)),
                     key=lambda r:r["logloss"])
        winners[kind] = chosen["index"]
    return winners,rows,int(hold.sum())


def evaluate(data, valid_slices, out):
    vy,vp,vf,vx = data["valid"]
    ty,tp,tf,tx = data["test"]
    winners,tuning,n_hold = select_half_life(vy,vp,vf,vx,valid_slices)
    specs = [("raw",None),("calibrated",None),("position_last_only",None),
             ("position_acc_only",None),
             ("position_acc_decay_days_7",CANDIDATES.index(("days",7.))),
             ("position_acc_decay_matched_groups_3",CANDIDATES.index(("matched_groups",3.))),
             ("position_acc_learned_decay_days",winners["days"]),
             ("position_acc_learned_decay_matched_groups",winners["matched_groups"])]
    masks = groups(tf)
    rows, fits, preds = [],{},{}
    fitted = {}
    for name,k in specs:
        print("Evaluating",name,flush=True)
        if name == "raw":
            p = tp
        else:
            cache_key = (name if name in ("calibrated","position_last_only") else "acc",k)
            if cache_key not in fitted:
                if name in ("calibrated","position_last_only"):
                    a,b = old_design(vp,vf,name),old_design(tp,tf,name)
                else:
                    a,b = design(vp,vf,vx,k),design(tp,tf,tx,k)
                model = fit_model(a,vy)
                q = model.predict_proba(b)[:,1]
                fitted[cache_key] = q,dict(coef=model[-1].coef_.tolist(),
                    intercept=model[-1].intercept_.tolist(),scaler_mean=model[0].mean_.tolist(),
                    scaler_scale=model[0].scale_.tolist())
            p,fits[name] = fitted[cache_key]
        preds[name] = p
        for g,mask in masks.items():
            rows.append(dict(model=name,group=g,**metrics(ty[mask],p[mask]),
                             coverage=float(mask.mean()),
                             actual_error_rate=float(1-ty[mask].mean()) if mask.any() else None))
    lookup = {(r["model"],r["group"]):r for r in rows}
    delta = []
    for name,k in specs:
        for baseline in ("calibrated","position_acc_only"):
            if name == baseline:
                continue
            for g in masks:
                a,b = lookup[name,g],lookup[baseline,g]
                r = dict(model=name,baseline=baseline,group=g,n=a["n"])
                for m in ("auc","error_pr_auc","acc","logloss"):
                    r["delta_"+m] = a[m]-b[m] if a[m] is not None and b[m] is not None else None
                delta.append(r)
    write_csv(out/"comparison.csv",rows)
    write_csv(out/"comparison_delta.csv",delta)
    write_csv(out/"validation_half_life.csv",tuning)
    for s,(y,p,f,x) in data.items():
        extra = {"pred_"+n:q for n,q in preds.items()} if s == "test" else {}
        np.savez_compressed(out/f"{s}_predictions.npz",y=y,p=p,part_features=f,
                            decay_features=x,**extra)
    for r in rows:
        if r["group"] in ("overall","position_history_available","position_history_2plus",
                          "position_history_acc_mixed"):
            print(r,flush=True)
    return dict(winners={kind:({"kind":"none","half_life":None} if k is None else
                 {"kind":CANDIDATES[k][0],"half_life":CANDIDATES[k][1]})
                 for kind,k in winners.items()},selection_events=n_hold,coefficients=fits)


def self_test():
    def rec(t, y, full=False, part=0, **kw):
        return dict(days_since_signup=t,session_index=0,exercise_id="a",
                    exercise_part_index=part,is_played_in_full=full,
                    exit_status="succeeded",events=[[["p"],"p",y]],**kw)
    # Tied records cannot observe each other; full and part are isolated;
    # string "False" and missing field must not be coerced or defaulted.
    r = [rec(1,0),rec(8,1),rec(8,0),rec(15,1),rec(16,1,True),
         rec(17,1,part=1),rec(18,1,"False"),rec(19,1)]
    r[-1].pop("is_played_in_full")
    r[-1]["is_play_full"] = False
    ev = lambda a:a["events"]
    keys = lambda a,e:[0]
    expected = [e for a in r for e in ev(a)]
    f = np.full((8,6),np.nan)
    f[:,5] = 0
    f[1,3:6] = f[2,3:6] = [0,0,1]
    f[3,3:6] = [np.nan,1/3,3]
    p = np.full(8,.6)
    x = reconstruct(r,expected,p,f,event_fn=ev,key_fn=keys)
    np.testing.assert_allclose(x[1],x[2])
    np.testing.assert_allclose(x[3,CANDIDATES.index(("days",7.))],1/2.5)
    np.testing.assert_allclose(x[3,CANDIDATES.index(("matched_groups",3.))],1/(2+2**(-1/3)))
    assert np.isnan(x[[0,4,5,6,7]]).all()
    # Same-day different sessions should differ for step decay, not daily decay.
    a = [rec(1,0),rec(1,1),rec(1,0)]
    for i,v in enumerate(a): v["session_index"] = i
    fa = np.full((3,6),np.nan); fa[:,5] = 0
    fa[1,3:6]=[0,0,1]; fa[2,3:6]=[1,.5,2]
    xa = reconstruct(a,[e for v in a for e in ev(v)],np.full(3,.5),fa,event_fn=ev,key_fn=keys)
    np.testing.assert_allclose(xa[2,:len(DAYS)],.5)
    assert xa[2,-1] > .5
    for k in (None,*range(len(CANDIDATES))):
        assert np.isfinite(design(p,f,x,k)).all()
    print("PASS: ACC decay, strict ties, full/part isolation, invalid/missing full flag, days vs matched groups, cache alignment",flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--previous_run",type=Path)
    ap.add_argument("--output_dir",type=Path)
    ap.add_argument("--raw_file",type=Path)
    ap.add_argument("--prepared_dir",type=Path)
    ap.add_argument("--self_test",action="store_true")
    a = ap.parse_args()
    self_test()
    if a.self_test: return
    d = a.previous_run or find_previous(Path("results"))
    out = a.output_dir or Path("results")/("position_acc_decay_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    if out.exists(): raise FileExistsError(out)
    print("Previous run:",d.resolve(),"\nOutput:",out.resolve(),flush=True)
    data,meta,valid_slices = load_features(d,a.raw_file,a.prepared_dir)
    out.mkdir(parents=True,exist_ok=False)
    report = evaluate(data,valid_slices,out)
    report.update(previous_run=str(d.resolve()),previous_protocol=meta,
                  candidates=CANDIDATES,validation_selection="student-disjoint 25% holdout; grid by logloss; refit all validation",
                  history_scope="exercise_id, exercise_part_index, exact bool is_played_in_full, static score position",
                  chronological_policy="strict earlier day/session groups; tied observations committed together",
                  days_unit="days_since_signup",step_unit="matched chronological groups per position; not total attempts",
                  raw_override=str(a.raw_file) if a.raw_file else None,
                  prepared_override=str(a.prepared_dir) if a.prepared_dir else None)
    (out/"acc_decay_protocol.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("Results:",out/"comparison.csv",out/"comparison_delta.csv",flush=True)


if __name__ == "__main__":
    main()

