"""CPU-only cross-student part retrieval smoke tests. Run in examples/.
Uses the original valid/test_predictions.npz and probe_protocol.json.
No KT retraining; no new inference; no hand-coded music similarity.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class Attempt:
    uid: str
    part: object
    time: tuple
    lo: int
    hi: int
    acc: float
    residual: float

    @property
    def n(self):
        return self.hi - self.lo


def load(prior, raw_override, prepared_override):
    from compare_part_history import stream_records, record_order, context_events
    from pykt.benchmark.context_rgcn_data import read_selected_students
    meta = json.loads((prior / "probe_protocol.json").read_text())
    protocol = meta["checkpoint_protocol"]
    splits = protocol["students"]
    if meta["students"] != splits:
        raise ValueError("Split metadata mismatch")
    sets = [set(splits[s]) for s in ("train", "valid", "test")]
    if any(not s for s in sets) or any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError("Checkpoint splits must be student-disjoint")
    ids = splits["valid"] + splits["test"]
    source = Path(prepared_override or protocol["source"])
    raw = Path(raw_override or meta["raw"])
    expected = read_selected_students(source / "student_sequences.json", ids)
    arrays, offsets = {}, {}
    for s in ("valid", "test"):
        with np.load(prior / (s + "_predictions.npz"), allow_pickle=False) as z:
            y, p = z["y"], z["p"]
        if y.ndim != 1 or y.shape != p.shape or not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError(f"{s}: invalid prediction arrays")
        off = 0
        for uid in splits[s]:
            e = expected[uid]
            end = off + len(e)
            if not np.array_equal(y[off:end], np.asarray([v[-1] for v in e])):
                raise ValueError(f"{s}/{uid}: cached labels misaligned")
            offsets[uid] = s, off, end
            off = end
        if off != len(y) or off != protocol["events"][s]:
            raise ValueError(f"{s}: event count mismatch")
        arrays[s] = y, p
    buckets = {u: [] for u in ids}
    print("Streaming raw JSON once:", raw, flush=True)
    for rec in stream_records(raw):
        u = str(rec.get("user_id"))
        if u in buckets and rec.get("play_mode") == "play":
            buckets[u].append(rec)
    attempts = {}
    for j, u in enumerate(ids, 1):
        s, off, end = offsets[u]
        y, p = arrays[s]
        cursor = off
        rows = []
        exp = expected.pop(u)
        for rec in sorted(buckets.pop(u), key=record_order):
            events = context_events(rec)
            if not events:
                continue
            stop = cursor + len(events)
            if events != exp[cursor-off:stop-off]:
                raise ValueError(f"Raw/prepared alignment mismatch {u} @ {cursor-off}")
            full = rec.get("is_played_in_full")
            if isinstance(full, str): full = {"t": True, "f": False}.get(full.lower().strip(), full)
            part = (str(rec["exercise_id"]), int(rec["exercise_part_index"]), full) if type(full) is bool else None
            t = (float(rec["days_since_signup"]), rec.get("session_index", 0))
            rows.append(Attempt(u, part, t, cursor, stop,
                                float(y[cursor:stop].mean()), float((y[cursor:stop]-p[cursor:stop]).mean())))
            cursor = stop
        if cursor != end:
            raise ValueError(f"{u}: event count mismatch")
        attempts[u] = rows
        if j % 10 == 0 or j == len(ids):
            print(f"Aligned {j}/{len(ids)} students", flush=True)
    return attempts, arrays, splits, meta


def aggregate(rows):
    """Equal-weight attempts (not notes), within a strictly tied timestamp."""
    return np.mean([(a.acc, a.residual) for a in rows], axis=0)


class Relations:
    def __init__(self, source_ids, attempts, min_notes, min_overlap, shrink):
        # Exactly one first-observed part estimate per source learner; ties
        # averaged; no repeat-attempt inflation and no target learner included.
        self.values = {}
        self.min_overlap = min_overlap
        self.shrink = shrink
        self.source_ids = frozenset(source_ids)
        self.pair_lookups = 0
        n = len(source_ids)
        for i, uid in enumerate(source_ids):
            seen = set()
            for _, batch in groupby(attempts[uid], key=lambda a: a.time):
                groups = defaultdict(list)
                for a in batch:
                    if a.part is not None and a.part not in seen:
                        groups[a.part].append(a)
                for part, group in groups.items():
                    seen.add(part)
                    eligible = [a for a in group if a.n >= min_notes]
                    if not eligible:
                        continue
                    if part not in self.values:
                        self.values[part] = np.full((n, 2), np.nan)
                    self.values[part][i] = aggregate(eligible)
        self.pair = lru_cache(maxsize=150000)(self._pair)

    def _pair(self, a, b):
        self.pair_lookups += 1
        if a not in self.values or b not in self.values:
            return 0, np.nan, np.nan
        x, y = self.values[a], self.values[b]
        mask = np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1)
        n = int(mask.sum())
        if n < self.min_overlap:
            return n, np.nan, np.nan
        x, y = x[mask], y[mask]
        x, y = x-x.mean(axis=0), y-y.mean(axis=0)
        denom = np.sqrt((x*x).sum(axis=0)*(y*y).sum(axis=0))
        corr = np.divide((x*y).sum(axis=0), denom, out=np.full(2, np.nan), where=denom > 1e-12)
        corr = np.clip(corr, -1, 1) * n/(n+self.shrink)
        return n, float(corr[0]), float(corr[1])

    def compare(self, a, b):
        return self.pair(*sorted((a,b)))


FEATURES = ("history_available", "history_acc", "history_residual",
            "relation_available", "supported_fraction", "mean_overlap", "supported_residual",
            "acc_corr_residual", "residual_corr_residual", "shuffled_corr_residual",
            "decay_supported_residual", "decay_residual_corr_residual",
            "target_population_available", "target_population_acc", "target_population_residual", "supported_count")
COL = {name:i for i,name in enumerate(FEATURES)}
GROUPS = ("overall", "first_part", "repeat_part", "first_exercise",
          "relation_available", "first_part_relation_available",
          "first_exercise_relation_available", "relation_unavailable",
          "target_population_unseen", "relation_2plus", "first_exercise_relation_2plus")


def weighted(values, scores, temp):
    z = np.asarray(scores)/temp
    w = np.exp(z - z.max())
    return float(np.average(values, weights=w))


def features_for_student(attempts, relation, args):
    """History is frozen before each tied timestamp; no same exercise transfer."""
    if attempts and attempts[0].uid in relation.source_ids:
        raise ValueError("Target learner contributed to relation matrix")
    seen_parts, seen_exercises, history = set(), set(), {}
    X, flags = [], []
    rng = np.random.default_rng(args.seed)
    for t, batch in groupby(attempts, key=lambda a:a.time):
        batch = list(batch)
        updates = defaultdict(list)
        # Select only most recent distinct historical parts; no same exercise.
        recent = sorted(history, key=lambda p: history[p][0], reverse=True)
        for a in batch:
            x = np.zeros(len(FEATURES), dtype=float)
            part = a.part
            first = part is not None and part not in seen_parts
            first_ex = part is not None and part[0] not in seen_exercises
            if part is not None:
                candidates = [p for p in recent if p[0] != part[0]][:args.max_history]
                if candidates:
                    values = np.asarray([history[p][1] for p in candidates])
                    x[:3] = (1, *values.mean(axis=0))
                    sims = np.asarray([relation.compare(part,p) for p in candidates])
                    ok = np.isfinite(sims[:,1:]).all(axis=1)
                    # Same candidates for both kinds of correlation and placebo.
                    if ok.any():
                        x[COL["supported_count"]] = ok.sum()
                        v, s = values[ok,1], sims[ok]
                        matched = [p for p,k in zip(candidates,ok) if k]
                        ages = np.asarray([max(0,t[0]-history[p][0][0]) for p in matched])
                        decay = -np.log(2)*ages/args.half_life
                        x[3:12] = (1, ok.mean(), s[:,0].mean(), v.mean(),
                                   weighted(v,s[:,1],args.temperature),
                                   weighted(v,s[:,2],args.temperature),
                                   weighted(v,rng.permutation(s[:,2]),args.temperature),
                                   weighted(v,decay,1.),
                                   weighted(v,s[:,2]/args.temperature+decay,1.))
                if part in relation.values:
                    pop = relation.values[part]
                    x[12:15] = (1,*np.nanmean(pop,axis=0))
                if a.n >= args.min_notes:
                    updates[part].append(a)
            avail = bool(x[3])
            X.append(x)
            flags.append([True,first,part is not None and not first,first_ex,
                          avail,first and avail,first_ex and avail,not avail,
                          part is not None and not bool(x[12]), x[COL["supported_count"]]>=2,
                          first_ex and x[COL["supported_count"]]>=2])
        # Commit all attempts only after all features for the tie were built.
        for a in batch:
            if a.part is not None:
                seen_parts.add(a.part)
                seen_exercises.add(a.part[0])
        for part, group in updates.items():
            history[part] = (t, aggregate(group))
    return np.asarray(X).reshape(-1,len(FEATURES)), np.asarray(flags,dtype=bool).reshape(-1,len(GROUPS))


MODEL_FEATURES = {
    "calibrated": [],
    "history_acc": ["history_available","history_acc"],
    "history_residual": ["history_available","history_residual"],
    "population_prior": ["target_population_available","target_population_acc","target_population_residual"],
    "relation_support": ["history_available","history_residual","relation_available","supported_fraction","mean_overlap","supported_count"],
    "matched_uniform": ["history_available","history_residual","relation_available","supported_fraction","mean_overlap","supported_count","supported_residual"],
}
for n, f in (("acc_corr","acc_corr_residual"), ("residual_corr","residual_corr_residual"),
             ("shuffled_corr","shuffled_corr_residual"), ("decay_uniform","decay_supported_residual")):
    # Replacement rather than additional feature: identical dimensionality.
    MODEL_FEATURES[n] = MODEL_FEATURES["matched_uniform"][:-1] + [f]
MODEL_FEATURES["decay_residual_corr"] = MODEL_FEATURES["matched_uniform"][:-1] + ["decay_residual_corr_residual"]
MODEL_FEATURES["population_plus_uniform"] = MODEL_FEATURES["matched_uniform"] + MODEL_FEATURES["population_prior"]
MODEL_FEATURES["population_plus_residual_corr"] = MODEL_FEATURES["residual_corr"] + MODEL_FEATURES["population_prior"]


def expand(p, rows, x, cols):
    logit = np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1-1e-6))
    design = np.empty((len(p), 1+len(cols)), dtype=np.float32)
    design[:,0] = logit
    for a, v in zip(rows, x):
        design[a.lo:a.hi,1:] = v[cols]
    return design


def collect(ids, attempts, by_user):
    rows = [a for u in ids for a in attempts[u]]
    x = np.concatenate([by_user[u][0] for u in ids],axis=0)
    flags = np.concatenate([by_user[u][1] for u in ids],axis=0)
    if not rows or len(rows)!=len(x) or np.any(~np.isfinite(x)):
        raise ValueError("Invalid attempt features")
    cursor = 0
    for a in rows:
        if a.lo != cursor:
            raise ValueError("Attempt offsets do not cover prediction cache")
        cursor = a.hi
    return rows,x,flags


def write_csv(path, rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def safe_metrics(y,p):
    if not len(y):
        return dict(n=0,auc=None,error_pr_auc=None,acc=None,logloss=None)
    mixed = len(np.unique(y))==2
    return dict(n=len(y),auc=float(roc_auc_score(y,p)) if mixed else None,
                error_pr_auc=float(average_precision_score(1-y,1-p)) if mixed else None,
                acc=float(np.mean((p>=.5)==y)),logloss=float(log_loss(y,p,labels=[0,1])))


def evaluate(attempts, arrays, splits, args, out):
    valid, test = splits["valid"], splits["test"]
    if len(valid)<max(3,args.folds):
        raise ValueError("Not enough validation learners for cross-fitting")
    by_user = {}
    # Out-of-fold calibration: each valid user's relationship map excludes
    # that learner. Test relation trained on all valid users, never test.
    for fold,(src,dst) in enumerate(KFold(args.folds,shuffle=True,random_state=args.seed).split(valid),1):
        source = [valid[i] for i in src]
        rel = Relations(source,attempts,args.min_notes,args.min_overlap,args.shrink)
        print(f"OOF {fold}: {len(source)} source students, {len(dst)} target students, {len(rel.values)} parts",flush=True)
        for i in dst:
            u=valid[i]; by_user[u]=features_for_student(attempts[u],rel,args)
        print("Pair cache:",rel.pair.cache_info(),flush=True)
        rel.pair.cache_clear()
    rel=Relations(valid,attempts,args.min_notes,args.min_overlap,args.shrink)
    print(f"TEST: {len(valid)} source students, {len(test)} test students, {len(rel.values)} parts",flush=True)
    for j,u in enumerate(test,1):
        by_user[u]=features_for_student(attempts[u],rel,args)
        if j%10==0 or j==len(test):
            print(f"Retrieved {j}/{len(test)} test students",flush=True)
    print("Pair cache:",rel.pair.cache_info(),flush=True)
    rel.pair.cache_clear()
    coverage = []
    collected = {}
    for s in ("valid","test"):
        rows,x,flags=collect(splits[s],attempts,by_user)
        collected[s]=(rows,x,flags)
        lens=np.asarray([a.n for a in rows])
        for i,g in enumerate(GROUPS):
            m=flags[:,i]
            coverage.append(dict(split=s,group=g,attempts=int(m.sum()),notes=int(lens[m].sum()),
                                 attempt_fraction=float(m.mean()),note_fraction=float(lens[m].sum()/lens.sum()),
                                 mean_overlap=float(x[m & flags[:,4],5].mean()) if (m & flags[:,4]).any() else None))
    write_csv(out/"coverage.csv",coverage)
    write_csv(out/"population_parts.csv",[dict(exercise_id=k[0],part_index=k[1],full=k[2],
                    source_students=int(np.isfinite(v[:,0]).sum())) for k,v in rel.values.items()])
    vy,vp=arrays["valid"]; ty,tp=arrays["test"]
    vr,vx,vf=collected["valid"]; tr,tx,tf=collected["test"]
    if len(np.unique(vy))!=2:
        raise ValueError("Validation labels have only one class")
    lens=np.asarray([a.n for a in tr])
    starts=np.asarray([a.lo for a in tr])
    actual=np.asarray([a.acc for a in tr])
    note_masks={g:np.repeat(tf[:,i],lens) for i,g in enumerate(GROUPS)}
    outrows, prows, coefficients={}, [], {}
    for name, feats in [("raw",None),*MODEL_FEATURES.items()]:
        print("Evaluating",name,flush=True)
        if feats is None:
            pred=tp
        else:
            cols=[COL[k] for k in feats]
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=500))
            model.fit(expand(vp,vr,vx,cols),vy)
            pred=model.predict_proba(expand(tp,tr,tx,cols))[:,1]
            coefficients[name]=dict(features=feats,coef=model[-1].coef_.tolist(),intercept=model[-1].intercept_.tolist(),
                     scaler_mean=model[0].mean_.tolist(),scaler_scale=model[0].scale_.tolist())
        partpred=np.add.reduceat(pred.astype(float),starts)/lens
        for i,g in enumerate(GROUPS):
            m=note_masks[g]
            r=dict(model=name,group=g,**safe_metrics(ty[m],pred[m]),coverage=float(m.mean()))
            outrows[name,g]=r
            am=tf[:,i]
            err=partpred[am]-actual[am]
            prows.append(dict(model=name,group=g,n_attempts=int(am.sum()),
                              mae=float(np.abs(err).mean()) if am.any() else None,
                              rmse=float(np.sqrt((err**2).mean())) if am.any() else None))
    write_csv(out/"comparison.csv",list(outrows.values()))
    write_csv(out/"part_metrics.csv",prows)
    deltas=[]
    for (n,g),r in outrows.items():
        for b in ("calibrated","history_residual","matched_uniform","decay_uniform","population_plus_uniform","shuffled_corr","acc_corr"):
            if n==b: continue
            baseline=outrows[b,g]
            deltas.append(dict(model=n,baseline=b,group=g,n=r["n"],**{
                "delta_"+k:r[k]-baseline[k] if r[k] is not None and baseline[k] is not None else None
                for k in ("auc","error_pr_auc","acc","logloss")}))
    write_csv(out/"comparison_delta.csv",deltas)
    for r in outrows.values():
        if r["group"] in ("overall","first_exercise_relation_2plus"):
            print(r,flush=True)
    return coefficients


def self_test():
    args=argparse.Namespace(min_notes=1,min_overlap=2,shrink=0.,max_history=8,temperature=.2,half_life=7.,seed=42)
    A=("a",0,False); B=("b",0,False); C=("c",0,False)
    src={}
    for j,v in enumerate((.1,.2,.3,.4)):
        u=str(j)
        src[u]=[Attempt(u,A,(1,0),0,1,.5+v,v),Attempt(u,B,(2,0),1,2,.5+v,v),
                Attempt(u,C,(3,0),2,3,.9-v,-v)]
    rel=Relations(list(src),src,1,2,0.)
    assert np.allclose(rel.compare(A,B),(4,1,1))
    assert np.allclose(rel.compare(B,C),(4,-1,-1))
    test=[Attempt("t",A,(0,0),0,1,.8,.2),Attempt("t",C,(1,0),1,2,.1,-.4),
          Attempt("t",B,(2,0),2,3,.4,-.1),Attempt("t",A,(2,0),3,4,.1,-.7)]
    x,f=features_for_student(test,rel,args)
    assert not x[0,0] and f[2,5] and x[2,COL["residual_corr_residual"]]>x[2,COL["supported_residual"]]
    changed=list(test)
    changed[2]=Attempt("t",B,(2,0),2,3,1.,.5)
    np.testing.assert_allclose(x,features_for_student(changed,rel,args)[0])
    # The second tied attempt cannot observe B's current outcome.
    assert f[2,1] and f[3,2]
    assert not f[3,1]
    try:
        features_for_student(src["0"],rel,args)
    except ValueError:
        pass
    else:
        raise AssertionError("Source learner leaked into target")
    print("PASS: known +/- correlations, identical support, strict ties, target-label independence, student isolation",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous_run",type=Path,default=Path("results/part480_position_20261231_144000"))
    p.add_argument("--raw_file",type=Path)
    p.add_argument("--prepared_dir",type=Path)
    p.add_argument("--output_dir",type=Path)
    p.add_argument("--folds",type=int,default=3)
    p.add_argument("--min_overlap",type=int,default=5)
    p.add_argument("--min_notes",type=int,default=5)
    p.add_argument("--max_history",type=int,default=32)
    p.add_argument("--shrink",type=float,default=10.)
    p.add_argument("--temperature",type=float,default=.2)
    p.add_argument("--half_life",type=float,default=7.)
    p.add_argument("--seed",type=int,default=3407)
    p.add_argument("--self_test",action="store_true")
    a=p.parse_args()
    self_test()
    if a.self_test:return
    if min(a.min_overlap,a.folds)<2 or min(a.min_notes,a.max_history)<1 or not all(math.isfinite(v) for v in (a.shrink,a.temperature,a.half_life)) or a.shrink<0 or min(a.temperature,a.half_life)<=0:
        p.error("Invalid hyperparameters")
    out=a.output_dir or Path("results")/("part_behavior_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    print("Previous:",a.previous_run.resolve(),"Output:",out.resolve(),flush=True)
    attempts,arrays,splits,meta=load(a.previous_run,a.raw_file,a.prepared_dir)
    out.mkdir(parents=True,exist_ok=False)
    coef=evaluate(attempts,arrays,splits,a,out)
    (out/"protocol.json").write_text(json.dumps(dict(
        args=vars(a), previous_protocol=meta, features=FEATURES,
        relation_source="valid learners only; OOF for valid calibration; all valid for test",
        history="latest eligible strictly earlier attempt per distinct other exercise scope; equal weight ties; 32 recent default",
        relation="pairwise Pearson on common source learners' first observed attempts, shrunk; identical support for both raw and residual",
        caveat="online KT probabilities; not frozen-at-part-start forecasts; no new inference",
        coefficients=coef),default=str,indent=2))
    print("Results:",out/"coverage.csv",out/"comparison.csv",out/"comparison_delta.csv",out/"part_metrics.csv",flush=True)


if __name__=="__main__":
    main()
