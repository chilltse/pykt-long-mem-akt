"""Frozen Q-DeepIRT: chronological attempt MAP and scalar fast/slow ablation."""
import argparse
import csv
import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.special import expit
from compare_deepirt_skill import (ROOT, build_model, forward, scoring_start,
                                   metric, write_csv, write_json)
from compare_part_history import stream_records
from pykt.benchmark.yousician_cdm_data import prepare
from pykt.benchmark.ukulele_skill_tags import SKILLS, VERSION
from attempt_bayes import design, fit, causal_fast


def dynamic_attempt(model, ids, y, q, state, device, seq_len):
    probs, abilities = [], []
    with torch.no_grad():
        for lo in range(0,len(y),seq_len):
            sl=slice(lo,lo+seq_len)
            yy=y[sl][None,:]
            z,state,vec=forward(model,ids[sl][None,:],yy,
                                np.ones_like(yy,dtype=bool),q[sl][None,:],
                                state,device,True)
            probs.append(z.sigmoid().cpu().numpy()[0])
            abilities.append(vec[0].cpu().numpy()[0])
        last=model.profile(state).cpu().numpy()[0]
    return np.concatenate(probs),np.concatenate(abilities),last,state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run_dir",type=Path,required=True)
    p.add_argument("--output_dir",type=Path,required=True)
    p.add_argument("--data_config",type=Path)
    p.add_argument("--raw_file",type=Path)
    p.add_argument("--chord_db",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--split",choices=("valid","test"),default="valid")
    p.add_argument("--prior_var",type=float,default=.04)
    p.add_argument("--process_var",type=float,default=.0025)
    p.add_argument("--rho",type=float,default=.85)
    p.add_argument("--fast_var",type=float,default=.25)
    p.add_argument("--ema",type=float,default=.1)
    p.add_argument("--maxiter",type=int,default=500)
    p.add_argument("--limit_students",type=int,default=0)
    p.add_argument("--tail_errors",type=int,default=5)
    p.add_argument("--tail_checks",type=int,default=100)
    args=p.parse_args()
    if not (args.prior_var>0 and args.process_var>=0 and args.fast_var>0
            and 0<=args.rho<1 and 0<args.ema<=1 and args.maxiter>0
            and min(args.limit_students,args.tail_errors,args.tail_checks)>=0):
        p.error("Invalid inference parameters")
    run=args.run_dir.resolve()
    proto=json.loads((run/"protocol.json").read_text())
    a=SimpleNamespace(**proto["args"])
    if list(proto["skills"])!=list(SKILLS) or proto["skill_version"]!=VERSION:
        raise ValueError("Checkpoint skill schema mismatch")
    dc=args.data_config or Path(a.data_config)
    raw=args.raw_file or Path(a.raw_file)
    chord=args.chord_db or (Path(a.chord_db) if a.chord_db else None)
    config=json.loads(dc.read_text())[a.dataset_name]
    data=prepare(config,a.fold,(a.train_students,a.valid_students,a.test_students),
                 a.subset_seed,ROOT/"examples",raw,stream_records,a.support_fraction,
                 a.stretch_min,a.shift_min,a.shift_hand_span,chord,a.log_every)
    if data["splits"]!=proto["splits"]:
        raise ValueError("Checkpoint split mismatch")
    for split in ("valid","test"):
        for entry in proto["partitions"][split]:
            s=data["students"][entry["user_id"]]
            if len(s["y"])!=entry["events"] or scoring_start(s,a.eval_scope)!=entry["score_start"]:
                raise ValueError("Checkpoint evaluation partition mismatch")
    # Check exact catalogue identity and training vocabulary, and map by key.
    with gzip.open(run/"item_catalogue.jsonl.gz","rt",encoding="utf-8") as f:
        old={r["key"]:r for r in map(json.loads,f)}
    if len(old)!=len(data["keys"]):
        raise ValueError("Checkpoint catalogue size mismatch")
    for i,key in enumerate(data["keys"]):
        r=old[key]
        if (r["train_item_id"]!=int(data["train_id"][i])
            or r["q"]!=data["q"][i].tolist() or r["known"]!=data["known"][i].tolist()):
            raise ValueError("Checkpoint item alignment mismatch: "+key)
    device=torch.device(args.device)
    model=build_model("Q-DeepIRT",data,a,device)
    model.load_state_dict(torch.load(run/"Q-DeepIRT"/"model.pt",map_location=device))
    model.eval()
    for param in model.parameters(): param.requires_grad_(False)
    with torch.no_grad():
        initial=model.profile(model.initial_state(1))[0].cpu().numpy().astype(float)
        difficulty=np.concatenate([model.item_difficulty(torch.as_tensor(
            data["train_id"][i:i+4096],device=device,dtype=torch.long)).cpu().numpy()
            for i in range(0,len(data["keys"]),4096)])
        bias=float(model.match_bias.cpu())
        x,offset=design(data["q"],difficulty,model.rasch_scale,bias)
        # Assert exact affine head equivalence before optimizing it offline.
        idx=np.arange(min(256,len(x)))
        t=torch.as_tensor(initial,device=device,dtype=torch.float32)
        z=model.match(t,torch.as_tensor(difficulty[idx],device=device),
                      torch.as_tensor(data["q"][idx],device=device,dtype=torch.float32))
        np.testing.assert_allclose(z.cpu().numpy(),x[idx]@initial+offset[idx],atol=3e-6)
    out=args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=False)
    write_json(out/"protocol.json",dict(args={k:str(v) if isinstance(v,Path) else v
               for k,v in vars(args).items()},source=str(run),skills=list(SKILLS),
               scoring="cold: frozen pre-attempt point estimate; online: causal only",
               covariance="local Gaussian Fisher/Schur approximation, not truncated at bounds",
               attempt="one nonempty aligned raw play record, including interrupted attempts",
               song="raw song_id only; missing IDs excluded from song subsets",
               initial_ability=initial.tolist(),checkpoint_fold=a.fold))
    names=("last","mean","ema","mle","map","bayes","fast_slow")
    cov0=np.eye(len(SKILLS))*args.prior_var
    noise=np.eye(len(SKILLS))*args.process_var
    prior=float(proto["training_prior"])
    parts=[]; tails=[]; checks=0
    # One row per scored attempt and model; predictions kept in arrays for pooled metrics.
    with (out/"attempt_profiles.csv").open("w",newline="") as f:
        fields=["uid","attempt","song_id","exercise_id","events","model",
                "boundary","info_trace","inactive_drift","fast_rms"]
        fields += [prefix+"_"+k for prefix in ("prior","posterior","sd","info") for k in SKILLS]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        users=data["splits"][args.split]
        if args.limit_students: users=users[:args.limit_students]
        for uid in users:
            s=data["students"][uid]; start=scoring_start(s,a.eval_scope)
            if start is None: continue
            means={m:initial.copy() for m in names}
            covs={m:cov0.copy() for m in ("bayes","fast_slow")}
            memory=None; songs=set(); exercises=set()
            for j,meta in enumerate(s["attempt_meta"]):
                lo,hi=meta["start"],meta["stop"]
                cat=s["item"][lo:hi]; y=s["y"][lo:hi]
                xx,oo=x[cat],offset[cat]; q=data["q"][cat]
                song=meta["song_id"]; exercise=meta["exercise_id"]
                song_known=isinstance(song,str) and bool(song)
                exercise_known=isinstance(exercise,str) and bool(exercise)
                mask=np.arange(lo,hi)>=start
                pre={m:v.copy() for m,v in means.items()}
                preds={m:expit(xx@v+oo) for m,v in pre.items()}
                # Score before fitting ANY current labels. Only online comparators
                # update their short-term predictions from already revealed labels.
                preds["fast_slow_online"]=causal_fast(xx,oo,y,pre["fast_slow"],
                                                      args.rho,args.fast_var)
                memory_before=memory
                online,theta,last,memory=dynamic_attempt(model,s["id"][lo:hi],y,q,
                                                        memory,device,a.seq_len)
                preds["deepirt_online"]=online
                means["last"]=last;means["mean"]=theta.mean(axis=0)
                ema=pre["ema"]
                for val in theta: ema=(1-args.ema)*ema+args.ema*val
                means["ema"]=ema
                altered=y.copy()
                if args.tail_errors: altered[-args.tail_errors:]=0
                check=(mask.any() and checks<args.tail_checks and args.tail_errors>0
                       and len(y)>=args.tail_errors and not np.array_equal(altered,y))
                if check:
                    checks+=1
                    _,alt_theta,alt_last,_=dynamic_attempt(model,s["id"][lo:hi],altered,q,
                                                           memory_before,device,a.seq_len)
                    alt_ema=pre["ema"]
                    for val in alt_theta: alt_ema=(1-args.ema)*alt_ema+args.ema*val
                    for method,value in (("last",alt_last),("mean",alt_theta.mean(axis=0)),("ema",alt_ema)):
                        tails.append(dict(uid=uid,attempt=j,model=method,
                            flipped=int((altered!=y).sum()),shift=float(np.linalg.norm(value-means[method]))))
                # MLE uses previous state for initialization, but no prior penalty.
                # Missing dimensions stay unchanged under the box optimizer.
                fits={}
                for m in ("mle","map","bayes","fast_slow"):
                    cov=None if m=="mle" else cov0 if m=="map" else covs[m]
                    kw=dict(rho=args.rho,fast_var=args.fast_var) if m=="fast_slow" else {}
                    result=fit(xx,oo,y,pre[m],cov,maxiter=args.maxiter,**kw)
                    means[m]=result["ability"];fits[m]=result
                    if m in covs: covs[m]=result["cov"]+noise
                    if check:
                        alt=fit(xx,oo,altered,pre[m],cov,maxiter=args.maxiter,**kw)
                        tails.append(dict(uid=uid,attempt=j,model=m,
                            flipped=int((altered!=y).sum()),shift=float(np.linalg.norm(
                            alt["ability"]-result["ability"]))))
                if mask.any():
                    groups=np.full(len(y),"unknown",dtype="<U12")
                    if song_known: groups[:]="repeat_song" if song in songs else "new_song"
                    exgroup=np.full(len(y),"unknown",dtype="<U15")
                    if exercise_known: exgroup[:]="repeat_exercise" if exercise in exercises else "new_exercise"
                    parts.append((y[mask],q[mask],groups[mask],exgroup[mask],
                                  {m:v[mask] for m,v in preds.items()}))
                    for m in names:
                        r=fits.get(m); sd=None if r is None or r["cov"] is None else np.sqrt(
                            np.maximum(np.diag(r["cov"]),0))
                        inactive=~q.any(axis=0)
                        row=dict(uid=uid,attempt=j,song_id=song,exercise_id=exercise,events=len(y),
                                 model=m,boundary=None if r is None else r["boundary"],
                                 info_trace=None if r is None else float(np.trace(r["info"])),
                                 inactive_drift=float(np.linalg.norm((means[m]-pre[m])[inactive])),
                                 fast_rms=None if r is None else float(np.sqrt(np.mean(r["fast"]**2))))
                        row.update({"prior_"+k:float(v) for k,v in zip(SKILLS,pre[m])})
                        row.update({"posterior_"+k:float(v) for k,v in zip(SKILLS,means[m])})
                        row.update({"sd_"+k:None if sd is None else float(sd[z])
                                    for z,k in enumerate(SKILLS)})
                        row.update({"info_"+k:None if r is None else float(r["info"][z,z])
                                    for z,k in enumerate(SKILLS)})
                        w.writerow(row)
                if song_known: songs.add(song)
                if exercise_known: exercises.add(exercise)
            print("Finished",uid,len(s["attempt_meta"]),"attempts",flush=True)
    if not parts: raise ValueError("No scored events")
    y,q,sg,eg=(np.concatenate([r[i] for r in parts]) for i in range(4))
    rows=[]; calibration=[]
    for m in parts[0][4]:
        pred=np.concatenate([r[4][m] for r in parts])
        subsets={"overall":np.ones(len(y),bool),"new_song":sg=="new_song",
                 "repeat_song":sg=="repeat_song","new_exercise":eg=="new_exercise",
                 "repeat_exercise":eg=="repeat_exercise"}
        subsets.update({"skill/"+k:q[:,i].astype(bool) for i,k in enumerate(SKILLS)})
        for label,mask in subsets.items():
            row=metric(y[mask],pred[mask],prior)
            row["brier"]=float(np.mean((y[mask]-pred[mask])**2)) if mask.any() else None
            ece=0.
            n=int(mask.sum())
            for b in range(10):
                selected=mask & (np.minimum((pred*10).astype(int),9)==b)
                count=int(selected.sum())
                if count:
                    forecast=float(pred[selected].mean()); actual=float(y[selected].mean())
                    ece+=count/n*abs(forecast-actual)
                    calibration.append(dict(model=m,subset=label,bin=b,events=count,predicted=forecast,observed=actual))
            row["ece10"]=ece if n else None
            rows.append(dict(model=m,protocol="online" if m.endswith("_online") else "cold",
                             subset=label,**row))
    write_csv(out/"summary.csv",rows)
    write_csv(out/"tail_sensitivity.csv",tails)
    write_csv(out/"calibration.csv",calibration)
    print("DONE",out,flush=True)


if __name__=="__main__":
    main()
