"""Yousician dynamic nine-skill DeepIRT: paired chronological TBPTT experiment."""
import argparse
import csv
import gzip
import json
import math
import random
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pykt.benchmark.yousician_cdm_data import prepare
from pykt.benchmark.ukulele_skill_tags import SKILLS, VERSION
from pykt.models.deep_irt_skill import SkillDeepIRT, MODELS
from compare_part_history import stream_records


def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False))


def write_csv(path,rows):
    if rows:
        with path.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def reset_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tensor(a,device,dtype):
    return torch.from_numpy(np.ascontiguousarray(a)).to(dtype=dtype).to(device)


def finite(x,where):
    if not bool(torch.isfinite(x).all().item()):
        raise FloatingPointError("Non-finite "+where)


def bernoulli_loss(z,y):
    return y*F.softplus(-z)+(1-y)*F.softplus(z)


def metric(y,p,prior):
    y=np.asarray(y,dtype=np.float64)
    p=np.asarray(p,dtype=np.float64)
    if not len(y):
        return dict(events=0,auc=None,acc=None,bce=None,error_pr_auc=None,
                    true_positive_rate=None,predicted_positive_rate=None,prediction_std=None,
                    train_prior_bce=None,bce_gain=None)
    if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():
        raise FloatingPointError("Invalid probabilities")
    two=np.unique(y).size==2
    pp=np.clip(p,1e-7,1-1e-7)
    bce=float(-np.mean(y*np.log(pp)+(1-y)*np.log1p(-pp)))
    prevalence=float(y.mean())
    base=float(-prevalence*np.log(prior)-(1-prevalence)*np.log1p(-prior))
    return dict(events=int(len(y)),auc=float(roc_auc_score(y,p)) if two else None,
                acc=float(((p>=.5)==y).mean()),bce=bce,
                error_pr_auc=float(average_precision_score(1-y,1-p)) if two else None,
                true_positive_rate=prevalence,predicted_positive_rate=float((p>=.5).mean()),
                prediction_std=float(p.std()),train_prior_bce=base,bce_gain=base-bce)


def groups(data,split,batch_size,rng=None):
    # Length bucket to limit padding; identical groups across model arms.
    uids=data["splits"][split]
    ordered=sorted(range(len(uids)),key=lambda u:len(data["students"][uids[u]]["y"]),reverse=True)
    batches=[ordered[i:i+batch_size] for i in range(0,len(ordered),batch_size)]
    if rng is not None:
        rng.shuffle(batches)
    return batches


def chunks(data,split,group,seq_len):
    """No windows shuffled within a student. One uninterrupted memory per lane."""
    students=[data["students"][data["splits"][split][u]] for u in group]
    n=max(len(s["y"]) for s in students)
    for start in range(0,n,seq_len):
        width=min(seq_len,n-start)
        shape=(len(group),width)
        ids=np.zeros(shape,np.int64)
        cat=np.full(shape,-1,np.int32)
        y=np.zeros(shape,np.uint8)
        valid=np.zeros(shape,np.bool_)
        q=np.zeros((*shape,len(SKILLS)),np.float32)
        for j,s in enumerate(students):
            k=max(0,min(width,len(s["y"])-start))
            if not k: continue
            sl=slice(start,start+k)
            ids[j,:k]=s["id"][sl]
            cat[j,:k]=s["item"][sl]
            y[j,:k]=s["y"][sl]
            valid[j,:k]=True
            q[j,:k]=data["q"][cat[j,:k]]
        yield start,ids,cat,y,valid,q


def forward(model,ids,y,valid,q,state,device,details=False):
    return model.forward_chunk(tensor(ids,device,torch.long),tensor(y,device,torch.long),
                               tensor(q,device,torch.float32),tensor(valid,device,torch.bool),
                               state,details=details)


def train_epoch(model,data,args,opt,device,epoch):
    model.train()
    rng=np.random.RandomState(args.seed+epoch)
    total,events=0.,0
    for group in groups(data,"train",args.batch_size,rng):
        state=None
        for start,ids,cat,y,valid,q in chunks(data,"train",group,args.seq_len):
            # Like standard KT, first interaction warms memory and is not scored.
            mask=valid.copy()
            if start==0: mask[:,0]=False
            opt.zero_grad()
            z,state,_=forward(model,ids,y,valid,q,state,device)
            finite(z,"training logits")
            if mask.any():
                keep=tensor(mask,device,torch.bool)
                target=tensor(y,device,torch.float32)
                loss=bernoulli_loss(z[keep],target[keep]).mean()
                finite(loss,"training loss")
                if epoch==1 and events==0:
                    # Cross-check the first real batch against NumPy, not merely
                    # a finite loss on an accelerator with unknown compatibility.
                    zz=z[keep].detach().cpu().numpy().astype(np.float64)
                    tt=y[mask].astype(np.float64)
                    ref=np.mean(tt*np.logaddexp(0.,-zz)+(1-tt)*np.logaddexp(0.,zz))
                    np.testing.assert_allclose(float(loss.detach().cpu()),ref,rtol=1e-4,atol=1e-6)
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                finite(norm,"gradient norm")
                opt.step()
                n=int(mask.sum())
                total+=float(loss.detach().cpu())*n
                events+=n
            # Preserve numerical memory across all consecutive chunks; truncate gradients only.
            state=state.detach()
    for label,param in model.named_parameters(): finite(param,"parameter "+label)
    expected=sum(max(0,len(data["students"][u]["y"])-1) for u in data["splits"]["train"])
    if events!=expected or not events:
        raise RuntimeError("Training event count mismatch")
    return total/events


def scoring_start(s,scope):
    if scope=="all": return 1
    return None if s["support_end"] is None else max(1,s["support_end"])


@torch.no_grad()
def evaluate(model,data,split,args,device,prior,details=False):
    model.eval()
    parts={k:[] for k in ("y","p","seen","cat","uid","event")}
    if details:
        parts.update(theta=[],difficulty=[])
    uids=data["splits"][split]
    for group in groups(data,split,args.batch_size):
        starts=[scoring_start(data["students"][uids[u]],args.eval_scope) for u in group]
        if all(s is None for s in starts): continue
        state=None
        for start,ids,cat,y,valid,q in chunks(data,split,group,args.seq_len):
            z,state,vectors=forward(model,ids,y,valid,q,state,device,details)
            finite(z,"evaluation logits")
            # Online evaluation: at event t predict BEFORE observing r[t].
            # The true response is then written for t+1, even in the query suffix.
            event=np.broadcast_to(np.arange(start,start+ids.shape[1],dtype=np.int32),ids.shape)
            keep=valid.copy()
            for j,s in enumerate(starts):
                keep[j] &= False if s is None else event[j]>=s
            if not keep.any(): continue
            p=z.sigmoid().cpu().numpy()
            uid=np.broadcast_to(np.array(group,dtype=np.int32)[:,None],ids.shape)
            for key,value in (("y",y),("p",p),("seen",ids>0),("cat",cat),("uid",uid),("event",event)):
                parts[key].append(value[keep])
            if details:
                for key,value in zip(("theta","difficulty"),vectors):
                    parts[key].append(value.cpu().numpy()[keep])
    if not parts["y"]:
        raise ValueError("No query events in "+split+" (try --eval_scope all for single-session users)")
    pred={k:np.concatenate(v,axis=0) for k,v in parts.items()}
    # Canonical order independent of bucketing and padding.
    order=np.lexsort((pred["event"],pred["uid"]))
    pred={k:v[order] for k,v in pred.items()}
    expected=sum(len(data["students"][u]["y"])-s for u in uids
                 for s in [scoring_start(data["students"][u],args.eval_scope)] if s is not None)
    if len(pred["y"])!=expected:
        raise RuntimeError("Evaluation event count mismatch")
    y,p,seen=pred["y"],pred["p"],pred["seen"]
    scores=dict(overall=metric(y,p,prior),seen=metric(y[seen],p[seen],prior),
                unseen=metric(y[~seen],p[~seen],prior))
    if details:
        scores["skill"]={}
        for j,name in enumerate(SKILLS):
            m=data["q"][pred["cat"],j].astype(bool)
            scores["skill"][name]=metric(y[m],p[m],prior)
    return scores,pred


def build_model(name,data,args,device):
    return SkillDeepIRT(len(data["seen"]),name,args.dim_s,args.size_m,args.dropout,
                        (args.ncd_hidden1,args.ncd_hidden2),args.rasch_scale).to(device)


def train_one(name,data,args,out,device,prior,reference):
    reset_seed(args.seed)
    m=build_model(name,data,args,device)
    m.set_base_rate(prior)
    opt=torch.optim.Adam(m.parameters(),lr=args.learning_rate)
    best,best_epoch,state=-float("inf"),0,None
    history=[]
    start=time.time()
    for ep in range(1,args.num_epochs+1):
        t=time.time()
        bce=train_epoch(m,data,args,opt,device,ep)
        scores,_=evaluate(m,data,"valid",args,device,prior)
        v=scores["overall"]
        score=v["auc"] if v["auc"] is not None else -v["bce"]
        row=dict(epoch=ep,train_bce=bce,seconds=time.time()-t,
                 **{"valid_"+k:x for k,x in v.items()})
        print(name,row,flush=True)
        history.append(row)
        if score>best+args.min_delta or state is None:
            best,best_epoch=score,ep
            state={k:x.detach().cpu().clone() for k,x in m.state_dict().items()}
        if ep-best_epoch>=args.patience: break
    if state is None: raise RuntimeError("No checkpoint")
    m.load_state_dict(state)
    torch.save(state,out/"model.pt")
    write_csv(out/"history.csv",history)
    results={}
    summary=dict(model=name,seed=args.seed,fold=args.fold,best_epoch=best_epoch,
                 epochs_run=len(history),trainable_parameters=sum(p.numel() for p in m.parameters()),
                 train_correct_rate=prior)
    for split in ("valid","test"):
        scores,pred=evaluate(m,data,split,args,device,prior,details=True)
        keys=("uid","event","cat","y","seen")
        if split not in reference:
            reference[split]={k:pred[k].copy() for k in keys}
        else:
            for k in keys:
                if not np.array_equal(reference[split][k],pred[k]):
                    raise RuntimeError("Across-model evaluation alignment mismatch: "+split+"/"+k)
        # Default retain actual vectors for every scored event. Optional save-space mode.
        if args.no_save_vectors:
            pred.pop("theta"); pred.pop("difficulty")
        np.savez_compressed(str(out/(split+"_predictions.npz")),**pred)
        results[split]=scores
        v=scores["overall"]
        if v["predicted_positive_rate"] in (0.,1.) and v["true_positive_rate"] not in (0.,1.):
            print("WARNING",name,split,"one-sided predictions at threshold 0.5",flush=True)
        if v["bce_gain"]<=0:
            print("WARNING",name,split,"BCE worse than training-only constant baseline",flush=True)
        print(name,split,v,flush=True)
        for group in ("overall","seen","unseen"):
            prefix=split if group=="overall" else split+"_"+group
            summary.update({prefix+"_"+k:x for k,x in scores[group].items()})
    write_json(out/"metrics.json",results)
    write_csv(out/"skill_metrics.csv",[dict(split=split,skill=k,**v)
              for split,r in results.items() for k,v in r["skill"].items()])
    # Export difficulty for each score identity, with cold IDs using the mean training embedding.
    m.eval()
    with torch.no_grad(), (out/"item_difficulty.csv").open("w",newline="") as f:
        w=csv.writer(f)
        cols=list(SKILLS) if m.vector else ["scalar"]
        w.writerow(["catalogue_id","train_item_id","seen",*cols])
        for lo in range(0,len(data["keys"]),4096):
            ids=data["train_id"][lo:lo+4096]
            d=m.item_difficulty(tensor(ids,device,torch.long)).cpu().numpy()
            for j,(i,dj) in enumerate(zip(ids,d),lo):
                w.writerow([j,int(i),int(i>0),*map(float,dj)])
    summary["seconds"]=time.time()-start
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_config",type=Path,default=ROOT/"configs/data_config.json")
    p.add_argument("--dataset_name",default="yousician_context")
    p.add_argument("--raw_file",type=Path,default=ROOT/"data/yousician_full/yousician_ukulele.json")
    p.add_argument("--output_dir",type=Path)
    p.add_argument("--fold",type=int,default=0)
    p.add_argument("--seed",type=int,default=3407)
    p.add_argument("--subset_seed",type=int,default=1024)
    p.add_argument("--train_students",type=int,default=30)
    p.add_argument("--valid_students",type=int,default=5)
    p.add_argument("--test_students",type=int,default=5)
    p.add_argument("--num_epochs",type=int,default=40)
    p.add_argument("--patience",type=int,default=10)
    p.add_argument("--min_delta",type=float,default=.0001)
    p.add_argument("--batch_size",type=int,default=8)
    p.add_argument("--seq_len",type=int,default=128)
    p.add_argument("--dim_s",type=int,default=32)
    p.add_argument("--size_m",type=int,default=50)
    p.add_argument("--dropout",type=float,default=.2)
    p.add_argument("--learning_rate",type=float,default=.001)
    p.add_argument("--ncd_hidden1",type=int,default=64)
    p.add_argument("--ncd_hidden2",type=int,default=32)
    p.add_argument("--rasch_scale",type=float,default=8.)
    p.add_argument("--support_fraction",type=float,default=.3)
    p.add_argument("--eval_scope",choices=("query","all"),default="query")
    p.add_argument("--stretch_min",type=int,default=2)
    p.add_argument("--shift_min",type=int,default=1)
    p.add_argument("--shift_hand_span",type=int,default=3)
    p.add_argument("--chord_db",type=Path)
    p.add_argument("--log_every",type=int,default=10000)
    p.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS))
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--no_save_vectors",action="store_true")
    p.add_argument("--preflight_only",action="store_true")
    args=p.parse_args()
    if (min(args.train_students,args.valid_students,args.test_students,args.log_every,args.min_delta)<0
        or min(args.seq_len,args.batch_size,args.num_epochs,args.patience,args.dim_s,args.size_m,
               args.ncd_hidden1,args.ncd_hidden2,args.stretch_min,args.shift_min,args.shift_hand_span)<1
        or not 0<=args.dropout<1 or not 0<args.support_fraction<1
        or not math.isfinite(args.learning_rate) or args.learning_rate<=0
        or not math.isfinite(args.rasch_scale) or args.rasch_scale<=0 or len(set(args.models))!=len(args.models)):
        p.error("Invalid experiment arguments")
    device=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device)
    if device.type=="cuda" and not torch.cuda.is_available(): p.error("CUDA unavailable")
    print("PyTorch",torch.__version__,"CUDA build",torch.version.cuda,"device",device,flush=True)
    if device.type=="cuda": print(torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0),flush=True)
    # Independent accelerator transfer, BCE and gradient reference before
    # expensive raw scanning (legacy PyTorch/CUDA combinations matter here).
    x=np.array([-8.,-1.,0.,1.,8.],np.float32)
    t=np.array([1.,0.,1.,0.,0.],np.float32)
    zz=tensor(x,device,torch.float32).requires_grad_(True)
    yy=tensor(t,device,torch.float32)
    np.testing.assert_array_equal(zz.detach().cpu().numpy(),x)
    raw=bernoulli_loss(zz,yy)
    np.testing.assert_allclose(raw.detach().cpu().numpy(),
        t*np.logaddexp(0.,-x)+(1-t)*np.logaddexp(0.,x),rtol=2e-5,atol=2e-6)
    raw.sum().backward()
    np.testing.assert_allclose(zz.grad.detach().cpu().numpy(),
        1/(1+np.exp(-x))-t,rtol=2e-5,atol=2e-6)
    # Real model forward/backward on selected device before expensive raw scan.
    reset_seed(args.seed)
    ids=np.array([[1,2,3],[3,2,1]],np.int64)
    y=np.array([[1,0,1],[0,1,0]],np.uint8)
    valid=np.ones_like(ids,dtype=np.bool_)
    q=np.eye(9,dtype=np.float32)[ids]
    for name in args.models:
        m=SkillDeepIRT(3,name,args.dim_s,args.size_m,args.dropout,
                       (args.ncd_hidden1,args.ncd_hidden2),args.rasch_scale).to(device)
        z,_,_=forward(m,ids,y,valid,q,None,device)
        loss=bernoulli_loss(z,tensor(y,device,torch.float32)).mean()
        finite(loss,"device preflight")
        loss.backward()
        finite(torch.nn.utils.clip_grad_norm_(m.parameters(),5.),"device preflight gradient")
        print("Preflight passed:",name,flush=True)
    del m
    if args.preflight_only: return
    out=args.output_dir or ROOT/"examples/results"/("deepirt_skill_train%d_fold%d_seed%d_%s"%
            (args.train_students,args.fold,args.seed,datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")))
    out=out.resolve(); out.mkdir(parents=True,exist_ok=False)
    print("New run:",out,flush=True)
    config=json.loads(args.data_config.read_text())[args.dataset_name]
    data=prepare(config,args.fold,(args.train_students,args.valid_students,args.test_students),
                 args.subset_seed,ROOT/"examples",args.raw_file,stream_records,args.support_fraction,
                 args.stretch_min,args.shift_min,args.shift_hand_span,args.chord_db,args.log_every)
    counts=[data["students"][u]["y"][1:] for u in data["splits"]["train"]]
    n=sum(len(y) for y in counts)
    prior=sum(int(y.sum(dtype=np.int64)) for y in counts)/n if n else 0.
    if not 0<prior<1: raise ValueError("Train scored events must contain both classes")
    partitions={}
    for split,users in data["splits"].items():
        rows=[]
        for u in users:
            s=data["students"][u]; end=1 if split=="train" else scoring_start(s,args.eval_scope)
            rows.append(dict(user_id=u,events=len(s["y"]),score_start=end,
                             scored_events=len(s["y"])-end if end is not None else 0))
        partitions[split]=rows
        print(split,len(users),"students",sum(r["events"] for r in rows),"events",
              sum(r["scored_events"] for r in rows),"scored",flush=True)
        if not sum(r["scored_events"] for r in rows): raise ValueError("Empty "+split)
    write_json(out/"protocol.json",dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        skills=SKILLS,skill_version=VERSION,skill_config=asdict(data["config"]),prepared_root=data["root"],
        splits=data["splits"],partitions=partitions,training_prior=prior,
        item_identity="canonical pre+cur six fields + gap adjacency; train-only ID vocabulary",
        memory="original DeepIRT erase/add; carry all chronological chunks; detach at chunk boundary",
        ability="DeepIRT scalar question-conditioned; Q/NCD fixed item-independent nine read heads",
        intercept="Q/NCD initialized from TRAIN-only prevalence; original scalar head unchanged",
        q_policy="known positives only; unknown treated as inactive; original known mask retained",
        evaluation="online predict before writing current true response; no parameter updates",
        cold="mean training item embedding and response-specific mean training interaction embedding",
        invalid_raw_records=data["invalid"]))
    with gzip.open(out/"item_catalogue.jsonl.gz","wt",encoding="utf-8") as f:
        for i,k in enumerate(data["keys"]):
            f.write(json.dumps(dict(catalogue_id=i,key=k,train_item_id=int(data["train_id"][i]),
                    q=data["q"][i].tolist(),known=data["known"][i].tolist()))+"\n")
    reference={}; rows=[]
    for name in args.models:
        dest=out/name; dest.mkdir()
        rows.append(train_one(name,data,args,dest,device,prior,reference))
        write_csv(out/"summary.csv",rows)
    print("DONE:",out,flush=True)


if __name__=="__main__":
    main()
