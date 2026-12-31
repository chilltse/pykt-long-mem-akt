"""Frozen-KT smoke test: exact score position vs same-KC other positions.
Run from examples/ on existing original position probe predictions. Python 3.7+.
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

sys.path.insert(0, str(Path.cwd()))
from compare_part_position_history import (
    context_events, position_keys, record_order, stream_records,
    groups, design as old_design, metrics, write_csv,
)

FEATURES = ("kc_other_acc","kc_other_n","kc_cross_part_acc","kc_cross_part_n",
            "paired_exact","paired_kc","paired_n","paired_exact_age","paired_kc_age",
            "day_matched_exact","day_matched_kc","day_matched_n",
            "context_paired_exact","context_paired_kc","context_paired_n")
I = {name:i for i,name in enumerate(FEATURES)}
CAP = 5


def full_flag(value):
    # The actual Yousician key is is_played_in_full, with t/f strings.
    if type(value) is bool:
        return value
    if isinstance(value,str):
        return {"t":True,"f":False}.get(value)
    return None


def get_keys(rec, events, key_fn):
    # Use the cluster's working key extractor. Old versions require a bool.
    keys = key_fn(rec, events)
    if len(keys) != len(events):
        raise ValueError("Position key length mismatch")
    if events and all(k is None for k in keys):
        normalized = dict(rec)
        normalized["is_played_in_full"] = full_flag(rec.get("is_played_in_full"))
        keys = key_fn(normalized, events)
        if len(keys) != len(events):
            raise ValueError("Normalized position key length mismatch")
    if events and all(k is None for k in keys):
        raise ValueError("Known t/f flag but key extractor returned no positions")
    return keys


class Hist:
    def __init__(self):
        self.n = self.s = 0
        self.days = {}
    def add(self, day, y):
        self.n += 1
        self.s += y
        n,s = self.days.get(day,(0,0))
        self.days[day] = n+1,s+y


EMPTY = Hist()


def total(h,sub=EMPTY):
    n,s = h.n-sub.n,h.s-sub.s
    if n < 0 or not 0 <= s <= n:
        raise ValueError("Invalid excluded history count")
    return (s/n if n else np.nan),n


def daily(h,sub,day):
    n,s=h.days.get(day,(0,0))
    a,b=sub.days.get(day,(0,0))
    n,s=n-a,s-b
    if n < 0 or not 0 <= s <= n:
        raise ValueError("Invalid excluded daily history")
    return n,s


def recent(h,sub,m,now):
    """Most recent m cases; fractional equal weighting at a tied day's cutoff."""
    left=m; score=age=0.
    for day in reversed(list(h.days)):
        n,s=daily(h,sub,day)
        if n:
            take=min(n,left)
            score+=take*s/n
            age+=take*(now-day)
            left-=take
            if left==0: break
    if left:
        raise ValueError("Insufficient recent history")
    return score/m,age/m


def count_pair(a,b,exclude,now,cap):
    m=min(cap,a.n,b.n-exclude.n)
    if m <= 0:
        return (np.nan,np.nan,0,np.nan,np.nan)
    x,ax=recent(a,EMPTY,m,now)
    y,ay=recent(b,exclude,m,now)
    return x,y,m,ax,ay


def day_pair(a,b,exclude,cap):
    """Same calendar day-since-signup buckets; same effective count and age."""
    left=cap; sx=sy=0.
    for day in reversed(list(a.days)):
        n,s=daily(a,EMPTY,day)
        nb,sb=daily(b,exclude,day)
        m=min(n,nb,left)
        if m:
            sx+=m*s/n; sy+=m*sb/nb; left-=m
        if left==0: break
    m=cap-left
    return (sx/m,sy/m,m) if m else (np.nan,np.nan,0)


def reconstruct(records, expected, p, original, cap=CAP,
                event_fn=context_events,key_fn=position_keys):
    if p.shape!=(len(expected),) or original.shape!=(len(expected),6):
        raise ValueError("Cache shape mismatch")
    x=np.full((len(expected),len(FEATURES)),np.nan)
    x[:,[I[k] for k in FEATURES if k.endswith("_n")]]=0
    check=np.full((len(expected),3),np.nan); check[:,2]=0
    exact=defaultdict(Hist); kc_all=defaultdict(Hist); kc_pos=defaultdict(Hist)
    kc_part=defaultdict(Hist); ctx_all=defaultdict(Hist); ctx_pos=defaultdict(Hist)
    previous={}; offset=0
    for (day,_),tied in groupby(sorted(records,key=record_order),
            key=lambda r:(r["days_since_signup"],r.get("session_index",0))):
        day=float(day)
        if not math.isfinite(day): raise ValueError("Non-finite days_since_signup")
        updates=defaultdict(list); pending=[]
        for rec in tied:
            events=event_fn(rec)
            if not events: continue
            end=offset+len(events)
            if events!=expected[offset:end]:
                raise ValueError("Raw/prepared mismatch at {}".format(offset))
            full=full_flag(rec.get("is_played_in_full"))
            if full is not None:
                part=(rec["exercise_id"],int(rec["exercise_part_index"]))
                scope=(*part,full)
                keys=get_keys(rec,events,key_fn)
                observed={}
                for j,(key,event) in enumerate(zip(keys,events)):
                    if key is None: continue
                    if key in observed: raise ValueError("Duplicate position in attempt")
                    pos=(scope,key); i=offset+j; y=event[-1]
                    if y not in (0,1): raise ValueError("Non-binary label")
                    attrs=event[0]
                    if len(attrs)!=9:
                        raise ValueError("Expected nine context attributes, got {}".format(len(attrs)))
                    # No response labels or model-specific IDs in these keys.
                    cur=(full,tuple(attrs[3:6]))
                    ctx=(full,tuple(attrs))
                    a=exact.get(pos,EMPTY)
                    if key in previous.get(scope,{}):
                        check[i,0]=previous[scope][key]
                    if a.n: check[i,1:]=a.s/a.n,a.n
                    b=kc_all.get(cur,EMPTY); bpos=kc_pos.get((cur,pos),EMPTY)
                    bpart=kc_part.get((cur,part),EMPTY)
                    ca=ctx_pos.get((ctx,pos),EMPTY); cb=ctx_all.get(ctx,EMPTY)
                    x[i,0:2]=total(b,bpos)
                    x[i,2:4]=total(b,bpart)
                    # Exact and KC candidate histories use identical current KC.
                    x[i,4:9]=count_pair(bpos,b,bpos,day,cap)
                    x[i,9:12]=day_pair(bpos,b,bpos,cap)
                    x[i,12:15]=count_pair(ca,cb,ca,day,cap)[:3]
                    observed[key]=y
                    pending.append((pos,part,cur,ctx,y))
                updates[scope].append(observed)
            offset=end
        # No current attempt or same day/session tie enters any predictor.
        for scope,attempts in updates.items():
            previous[scope]=attempts[0] if len(attempts)==1 else {}
        for pos,part,cur,ctx,y in pending:
            exact[pos].add(day,y); kc_all[cur].add(day,y)
            kc_pos[(cur,pos)].add(day,y); kc_part[(cur,part)].add(day,y)
            ctx_all[ctx].add(day,y); ctx_pos[(ctx,pos)].add(day,y)
    if offset!=len(expected): raise ValueError("Raw/prepared length mismatch")
    bad=~np.isclose(check,original[:,3:6],rtol=0,atol=1e-10,equal_nan=True)
    if bad.any():
        ix=np.flatnonzero(bad.any(axis=1))[:5]
        raise ValueError("Original history alignment changed: rows {} rebuilt {} cached {}".format(
            ix.tolist(),check[ix].tolist(),original[ix,3:6].tolist()))
    for left,right,count in ((4,5,6),(9,10,11),(12,13,14)):
        mask=x[:,count]>0
        if not np.array_equal(np.isfinite(x[:,left]),mask) or not np.array_equal(np.isfinite(x[:,right]),mask):
            raise ValueError("Paired support mismatch")
    return x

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


def load_features(d, raw_override, prepared_override, cap):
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
    extra = {s: np.full((len(cache[s][0]), len(FEATURES)), np.nan) for s in cache}
    for i, uid in enumerate(ids, 1):
        s, sl = slices[uid]
        _, p, f = cache[s]
        try:
            extra[s][sl] = reconstruct(buckets.pop(uid), expected.pop(uid), p[sl], f[sl], cap)
        except Exception as e:
            raise RuntimeError("Alignment failed for {} / {}".format(s,uid)) from e
        if i % 10 == 0 or i == len(ids):
            print(f"Aligned {i}/{len(ids)} students", flush=True)
    return {s: (*cache[s], extra[s]) for s in cache}, meta



MODELS = {
    "raw":(),
    "calibrated":(),
    "position_acc_only":("exact",),
    "kc_other_acc":("kc_other_acc",),
    "kc_cross_part_acc":("kc_cross_part_acc",),
    "exact_plus_kc_other":("exact","kc_other_acc"),
    "paired_exact":("paired_exact",),
    "paired_kc":("paired_kc",),
    "paired_exact_plus_kc":("paired_exact","paired_kc"),
    "day_matched_exact":("day_matched_exact",),
    "day_matched_kc":("day_matched_kc",),
    "context_paired_exact":("context_paired_exact",),
    "context_paired_kc":("context_paired_kc",),
}


def design(p,f,x,name):
    if name=="position_acc_only": return old_design(p,f,name)
    a=[old_design(p,f,"calibrated")]
    for j,key in enumerate(MODELS[name]):
        col=f[:,4] if key=="exact" else x[:,I[key]]
        a.append(np.nan_to_num(col,nan=.5))
        # Paired features share the same missingness indicator.
        if not (name=="paired_exact_plus_kc" and j==1):
            a.append(np.isnan(col).astype(float))
    return np.column_stack(a)


def masks(f,x):
    r=groups(f)
    r.update(
        kc_other_available=x[:,I["kc_other_n"]]>0,
        kc_cross_part_available=x[:,I["kc_cross_part_n"]]>0,
        first_part_kc_available=(f[:,0]==0)&(x[:,I["kc_other_n"]]>0),
        no_exact_but_kc=(f[:,5]==0)&(x[:,I["kc_other_n"]]>0),
        common_support=(f[:,5]>0)&(x[:,I["kc_other_n"]]>0),
        cross_part_common_support=(f[:,5]>0)&(x[:,I["kc_cross_part_n"]]>0),
        paired_common_support=x[:,I["paired_n"]]>0,
        paired_2plus=x[:,I["paired_n"]]>=2,
        paired_different_acc=(x[:,I["paired_n"]]>0)&(np.abs(x[:,I["paired_exact"]]-x[:,I["paired_kc"]])>1e-10),
        day_matched_support=x[:,I["day_matched_n"]]>0,
        day_matched_2plus=x[:,I["day_matched_n"]]>=2,
        context_paired_support=x[:,I["context_paired_n"]]>0,
        context_paired_2plus=x[:,I["context_paired_n"]]>=2,
    )
    return r


def evaluate(data,out):
    vy,vp,vf,vx=data["valid"]; ty,tp,tf,tx=data["test"]
    if len(np.unique(vy))!=2: raise ValueError("Validation requires both classes")
    mm=masks(tf,tx); rows=[]; preds={}; fits={}
    for name in MODELS:
        print("Evaluating",name,flush=True)
        if name=="raw": p=tp
        else:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000))
            model.fit(design(vp,vf,vx,name),vy)
            p=model.predict_proba(design(tp,tf,tx,name))[:,1]
            fits[name]=dict(coef=model[-1].coef_.tolist(),intercept=model[-1].intercept_.tolist(),
                scaler_mean=model[0].mean_.tolist(),scaler_scale=model[0].scale_.tolist())
        preds[name]=p
        for g,mask in mm.items():
            rows.append(dict(model=name,group=g,**metrics(ty[mask],p[mask]),
                coverage=float(mask.mean()),actual_error_rate=float(1-ty[mask].mean()) if mask.any() else None))
    write_csv(out/"comparison.csv",rows)
    lookup={(r["model"],r["group"]):r for r in rows}
    pairs=[
        ("position_acc_only","kc_other_acc","common_support"),
        ("position_acc_only","kc_cross_part_acc","cross_part_common_support"),
        ("exact_plus_kc_other","position_acc_only","common_support"),
        ("kc_other_acc","calibrated","first_part_kc_available"),
        ("kc_cross_part_acc","calibrated","first_part_kc_available"),
        ("kc_other_acc","calibrated","no_exact_but_kc"),
        ("kc_cross_part_acc","calibrated","no_exact_but_kc"),
        ("paired_exact","paired_kc","paired_common_support"),
        ("paired_exact","paired_kc","paired_2plus"),
        ("paired_exact","paired_kc","paired_different_acc"),
        ("paired_exact_plus_kc","paired_exact","paired_common_support"),
        ("paired_exact_plus_kc","paired_kc","paired_common_support"),
        ("day_matched_exact","day_matched_kc","day_matched_support"),
        ("day_matched_exact","day_matched_kc","day_matched_2plus"),
        ("context_paired_exact","context_paired_kc","context_paired_support"),
        ("context_paired_exact","context_paired_kc","context_paired_2plus"),
    ]
    delta=[]
    for a,b,g in pairs:
        x,y=lookup[a,g],lookup[b,g]
        r=dict(model=a,baseline=b,group=g,n=x["n"],coverage=x["coverage"])
        for k in ("auc","error_pr_auc","acc","logloss"):
            r[k+"_model"]=x[k];r[k+"_baseline"]=y[k]
            r["delta_"+k]=x[k]-y[k] if x[k] is not None and y[k] is not None else None
        delta.append(r);print(r,flush=True)
    write_csv(out/"key_comparisons.csv",delta)
    for split,(y,p,f,x) in data.items():
        extra={"pred_"+k:v for k,v in preds.items()} if split=="test" else {}
        np.savez_compressed(out/(split+"_predictions.npz"),y=y,p=p,part_features=f,kc_features=x,**extra)
    support=tx[:,I["paired_n"]]>0
    age={}
    if support.any():
        for key in ("paired_n","paired_exact_age","paired_kc_age"):
            age[key+"_mean"]=float(tx[support,I[key]].mean())
    return dict(fits=fits,paired_support=int(support.sum()),paired_age_diagnostics=age)


def self_test():
    def row(day,session,key,y,full="f",part=0,context="a"):
        attrs=[context]*3+["1","2","3"]+["z"]*3
        return dict(days_since_signup=day,session_index=session,exercise_id="s",
            exercise_part_index=part,is_played_in_full=full,exit_status="succeeded",
            events=[[attrs,"id",y]],keys=[key])
    ev=lambda r:r["events"]
    # Mimic the older position_keys implementation which accepts only bool.
    def key_fn(r,e):
        return r["keys"] if type(r["is_played_in_full"]) is bool else [None]*len(e)
    rr=[row(1,0,"a",0),row(1,0,"b",1),row(2,0,"a",1),
        row(2,0,"a",0),row(2,1,"b",0),row(3,0,"a",1),
        row(3,1,"a",0,"t"),row(4,0,"c",1,part=1),
        row(5,0,"a",1,"f",context="different"),row(6,0,"a",0,"unknown")]
    expected=[e for r in rr for e in ev(r)]
    f=np.full((len(rr),6),np.nan);f[:,5]=0
    # Cached exact prior checks, including overlapping tie group.
    f[2,3:6]=f[3,3:6]=[np.nan,0,1]
    f[4,3:6]=[np.nan,1,1]
    f[5,3:6]=[np.nan,1/3,3]
    f[8,3:6]=[np.nan,.5,4]
    # Actual latest attempts with a single observation: last b at day 2,
    # t/full, and a at day 3 f before part 1. Correct the only exact carryover.
    f[8,3]=1
    f[4,3]=np.nan
    # day1 two tied attempts; no latest position from them.
    p=np.full(len(rr),.6)
    x=reconstruct(rr,expected,p,f,event_fn=ev,key_fn=key_fn)
    assert x[0,I["kc_other_n"]]==x[1,I["kc_other_n"]]==0
    np.testing.assert_allclose(x[2],x[3],equal_nan=True)
    np.testing.assert_allclose(x[2,4:7],[0,1,1])
    np.testing.assert_allclose(x[2,9:12],[0,1,1])
    assert x[6,I["kc_other_n"]]==0  # t and f distinct
    assert x[7,I["kc_cross_part_n"]]>0
    assert x[8,I["context_paired_n"]]==0 # different context
    assert x[9,I["kc_other_n"]]==0
    for name in MODELS:
        assert np.isfinite(design(p,f,x,name)).all()
    print("PASS: actual t/f flags, legacy key adapter, exact cache check, strict ties, nonexact exclusion, equal count/day/context matching, all designs",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--previous_run",type=Path)
    ap.add_argument("--output_dir",type=Path)
    ap.add_argument("--raw_file",type=Path)
    ap.add_argument("--prepared_dir",type=Path)
    ap.add_argument("--match_cap",type=int,default=CAP)
    ap.add_argument("--self_test",action="store_true")
    a=ap.parse_args()
    if a.match_cap<1:ap.error("match cap must be positive")
    self_test()
    if a.self_test:return
    d=a.previous_run or find_previous(Path("results"))
    out=a.output_dir or Path("results")/("position_vs_kc_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    if out.exists():raise FileExistsError(out)
    print("Previous run:",d.resolve(),"\nOutput:",out.resolve(),flush=True)
    data,meta=load_features(d,a.raw_file,a.prepared_dir,a.match_cap)
    out.mkdir(parents=True,exist_ok=False)
    report=evaluate(data,out)
    report.update(previous_run=str(d.resolve()),previous_protocol=meta,features=FEATURES,
        current_kc="event attributes [3:6] (frets,strings,duration); same full flag",
        context_kc="all nine attributes; same full flag",
        exact_position="exercise/part/full/static prefix and index; verified against old cache",
        matching="same effective observation count capped at match_cap, newest days; equal fractional weights for ties; day-matched control identical age buckets",
        match_cap=a.match_cap,history="strictly earlier day/session groups, no within-group leakage",
        calibration="validation students only",evaluate="test students only",
        raw_override=str(a.raw_file) if a.raw_file else None,prepared_override=str(a.prepared_dir) if a.prepared_dir else None)
    (out/"position_vs_kc_protocol.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("Results:",out/"comparison.csv",out/"key_comparisons.csv",flush=True)


if __name__=="__main__":
    main()
