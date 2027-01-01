"""Paired static NeuralCDM Experiment B, using original student-disjoint Yousician fold."""
import argparse
import csv
import gzip
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pykt.benchmark.yousician_cdm_data import prepare, aggregate, training_arrays
from pykt.benchmark.ukulele_skill_tags import SKILLS, VERSION
from pykt.models.neural_cdm import NeuralCDM
from compare_part_history import stream_records

MODELS = ("NeuralCDM-All", "NeuralCDM-Q")


def json_write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


def csv_write(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def metric(y, p, baseline_rate=None):
    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise FloatingPointError("Non-finite or out-of-range probability: do not score")
    if not len(y):
        return dict(events=0, auc=None, acc=None, bce=None, error_pr_auc=None,
                    true_positive_rate=None, predicted_positive_rate=None, prediction_std=None,
                    prediction_min=None, prediction_max=None, train_prior_bce=None, bce_gain=None)
    two = len(np.unique(y)) == 2
    bce = float(log_loss(y,np.clip(p.astype(np.float64),1e-7,1-1e-7),labels=[0,1]))
    true_rate = float(np.mean(y,dtype=np.float64))
    base = None if baseline_rate is None else float(-true_rate*np.log(baseline_rate)
                                        -(1-true_rate)*np.log1p(-baseline_rate))
    return dict(events=int(len(y)), auc=float(roc_auc_score(y,p)) if two else None,
                acc=float(np.mean((p >= .5) == y)),
                bce=bce, error_pr_auc=float(average_precision_score(1-y,1-p)) if two else None,
                true_positive_rate=true_rate, predicted_positive_rate=float(np.mean(p>=.5)),
                prediction_std=float(np.std(p.astype(np.float64))),
                prediction_min=float(p.min()), prediction_max=float(p.max()),
                train_prior_bce=base, bce_gain=None if base is None else base-bce)


def reset_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tensor(x, device, dtype):
    # Explicit CPU conversion before moving to accelerator, including dtype.
    # Do not depend on direct NumPy -> CUDA as_tensor on legacy installations.
    return torch.from_numpy(np.ascontiguousarray(x)).to(dtype=dtype).to(device)


def require_finite(x, where):
    finite = bool(torch.isfinite(x).all().item()) if torch.is_tensor(x) else bool(np.isfinite(x))
    if not finite:
        raise FloatingPointError("Non-finite tensor at " + where)


def weighted_bce(logits, targets, weights):
    # Exact Bernoulli NLL (including fractional aggregate targets).
    # Explicit stable softplus rather than the fused legacy BCE kernel.
    return weights * (targets * F.softplus(-logits) +
                      (1-targets) * F.softplus(logits))


def device_preflight(device):
    """Known nonzero loss, analytic gradient, and dtype/transfer checks."""
    x = np.array([-8., -1., 0., 1., 8.], dtype=np.float32)
    y = np.array([1., .25, .5, .75, 0.], dtype=np.float32)
    w = np.array([3., 4., 2., 4., 5.], dtype=np.float32)
    z = tensor(x,device,torch.float32).requires_grad_(True)
    t, n = tensor(y,device,torch.float32), tensor(w,device,torch.float32)
    for got, expected in ((z,x),(t,y),(n,w)):
        np.testing.assert_array_equal(got.detach().cpu().numpy(),expected)
    raw = weighted_bce(z,t,n)
    expected = w*(y*np.logaddexp(0.,-x)+(1-y)*np.logaddexp(0.,x))
    np.testing.assert_allclose(raw.detach().cpu().numpy(),expected,rtol=2e-5,atol=2e-6)
    raw.sum().backward()
    np.testing.assert_allclose(z.grad.detach().cpu().numpy(),
                               w*(1/(1+np.exp(-x))-y),rtol=2e-5,atol=2e-6)
    # Probe actual monotone model, not just BCE kernels: mixed Q masks,
    # strict active slope and zero inactive ability/difficulty derivatives.
    m = NeuralCDM(3, 3).to(device)
    theta = torch.zeros((3,9), device=device, requires_grad=True)
    items = tensor(np.array([1,2,3]),device,torch.long)
    q = torch.zeros_like(theta)
    q[0,0], q[1,1], q[1,2] = 1., 1., 1. # singleton, multi-skill, and zero Q
    z = m.logits(theta,items,q)
    require_finite(z,"model preflight logits")
    z.sum().backward()
    active = q.bool()
    require_finite(theta.grad,"model preflight ability gradient")
    dg = m.difficulty.weight.grad[items]
    require_finite(dg,"model preflight difficulty gradient")
    if not (bool((theta.grad[active] > .01).all().item()) and
            bool((dg[active] < -.01).all().item()) and
            bool((theta.grad[~active] == 0).all().item()) and
            bool((dg[~active] == 0).all().item())):
        raise RuntimeError("Monotone model gradient or Q-mask preflight failed")
    print("Device preflight passed: weighted BCE, gradients and strict Q-mask slopes", device, flush=True)


def training_checks(arrays, tensors, expected_events):
    u,i,y,n = arrays
    if not len(y) or not np.isfinite(y).all() or not np.isfinite(n).all():
        raise ValueError("Invalid aggregated training arrays")
    if not ((0 <= y)&(y <= 1)).all() or not (n>0).all() or not (n==np.floor(n)).all():
        raise ValueError("Invalid training response rates or counts")
    total = float(np.sum(n,dtype=np.float64))
    if total != expected_events:
        raise ValueError("Aggregated event count mismatch")
    for src,dst in zip(arrays,tensors):
        if not np.array_equal(src,dst.detach().cpu().numpy()):
            raise RuntimeError("CPU/device training array transfer mismatch")
    rate = y.astype(np.float64)
    weight = n.astype(np.float64)
    middle=(rate>0)&(rate<1)
    r=rate[middle]
    floor=float(np.sum(weight[middle]*(-r*np.log(r)-(1-r)*np.log1p(-r)))/total)
    prevalence=float(np.sum(weight*rate)/total)
    if not 0 < prevalence < 1:
        raise ValueError("Expected both correct and incorrect training responses")
    print("Training audit: events=%d pairs=%d correct_rate=%.6f entropy_floor=%.6f count_range=[%g,%g]" %
          (total,len(y),prevalence,floor,n.min(),n.max()),flush=True)
    return total, floor


def check_epoch_bce(value, floor):
    # A static predictor gives one probability per aggregated user/item.
    # Its BCE cannot fall below weighted empirical Bernoulli entropy.
    if not np.isfinite(value) or value < floor - 1e-5 or value < 0:
        raise FloatingPointError("Impossible training BCE=%g (entropy lower bound=%g). "
                                 "Check PyTorch/CUDA and retry --device cpu." % (value,floor))


def calibration(model, s, q_table, prior, args, device):
    """Only optimize a new nine-dimensional user logit vector on seen support."""
    end = s["support_end"]
    ids, y = s["id"][:end], s["y"][:end]
    seen = ids > 0
    if not seen.any():
        return prior.clone(), 0
    unique, rate, counts = aggregate(ids[seen], y[seen])
    i = tensor(unique, device, torch.long)
    targets = tensor(rate, device, torch.float32)
    weights = tensor(counts, device, torch.float32)
    q = q_table[i]
    theta = prior.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=args.calibration_lr)
    # Shared model frozen by evaluate(). Aggregate identical seen items to
    # preserve the exact response BCE, no gradients or labels from query.
    total_weight = weights.sum()
    for _ in range(args.calibration_steps):
        opt.zero_grad()
        for lo in range(0, len(i), args.batch_size):
            sl = slice(lo,lo+args.batch_size)
            pred = model.logits(theta, i[sl], q[sl])
            require_finite(pred,"calibration logits")
            loss = weighted_bce(pred, targets[sl], weights[sl]).sum()/total_weight
            require_finite(loss,"calibration loss")
            loss.backward()
        (args.calibration_l2*(theta-prior).square().mean()).backward()
        require_finite(theta.grad,"calibration gradient")
        torch.nn.utils.clip_grad_norm_([theta], 5.)
        opt.step()
        require_finite(theta,"calibrated ability")
    return theta.detach(), int(seen.sum())


def evaluate(model, data, split, model_q, q_table, args, device, details=False, baseline_rate=None):
    model.eval()
    original = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    prior, cold = model.priors(q_table)
    parts = {k:[] for k in ("y","p","seen","cat","uid","event")}
    profiles = []
    try:
        for u, uid in enumerate(data["splits"][split]):
            s = data["students"][uid]
            end = s["support_end"]
            if end is None:
                continue
            theta, calibrated_n = calibration(model,s,q_table,prior,args,device)
            query_id, cat, y = s["id"][end:], s["item"][end:], s["y"][end:]
            probs = []
            with torch.no_grad():
                for lo in range(0,len(y),args.batch_size):
                    sl = slice(lo,lo+args.batch_size)
                    i = tensor(query_id[sl],device,torch.long)
                    q = tensor(model_q[cat[sl]],device,torch.float32)
                    pred = model.logits(theta,i,q,cold=cold)
                    require_finite(pred,"query logits for %s/%s" % (split,uid))
                    probs.append(pred.sigmoid().cpu().numpy())
            prob = np.concatenate(probs)
            n = len(y)
            for k,val in (("y",y),("p",prob),("seen",query_id>0),("cat",cat),
                          ("uid",np.full(n,u,np.int32)),("event",np.arange(end,end+n,dtype=np.int32))):
                parts[k].append(val)
            if details:
                row = dict(split=split,user_id=uid,support_events=end,calibrated_seen_events=calibrated_n,
                           query_events=n, cold_support_events=end-calibrated_n)
                active = data["q"][s["item"][:end][s["id"][:end]>0]].sum(axis=0)
                row.update({name:float(v) for name,v in zip(SKILLS,theta.sigmoid().cpu().numpy())})
                row.update({"support_"+name:int(v) for name,v in zip(SKILLS,active)})
                profiles.append(row)
    finally:
        for p, flag in zip(model.parameters(),original):
            p.requires_grad_(flag)
    if not parts["y"]:
        raise ValueError("No evaluable students with >=2 chronological session groups for "+split)
    result = {k:np.concatenate(v) for k,v in parts.items()}
    y,p,seen = result["y"],result["p"],result["seen"]
    scores = dict(overall=metric(y,p,baseline_rate),seen=metric(y[seen],p[seen],baseline_rate),unseen=metric(y[~seen],p[~seen],baseline_rate))
    if details:
        scores["skill"] = {name:metric(y[mask],p[mask],baseline_rate) for j,name in enumerate(SKILLS)
                           for mask in [data["q"][result["cat"],j].astype(bool)]}
    return scores,profiles,result


def make_optimizer(model, learning_rate, embedding_lr):
    return torch.optim.Adam([
        {"params": model.net.parameters(), "lr": learning_rate},
        {"params": list(model.student.parameters()) + list(model.difficulty.parameters()) +
                   list(model.discrimination.parameters()), "lr": embedding_lr}
    ])


def train_model(name, data, arrays, args, out, device):
    reset_seed(args.seed)
    model_q = np.ones_like(data["q"]) if name == MODELS[0] else data["q"]
    q_train = np.concatenate((np.zeros((1,len(SKILLS)),np.uint8),model_q[data["seen"]]),axis=0)
    q_table = tensor(q_train,device,torch.float32)
    model = NeuralCDM(len(data["splits"]["train"]),len(data["seen"]),len(SKILLS),
                      hidden=(args.hidden1,args.hidden2)).to(device)
    u,i,y,n = [tensor(a,device,d) for a,d in zip(arrays,(torch.long,torch.long,torch.float32,torch.float32))]
    expected_events = sum(len(data["students"][uid]["y"]) for uid in data["splits"]["train"])
    total_events, entropy_floor = training_checks(arrays,(u,i,y,n),expected_events)
    baseline_rate = float(np.average(arrays[2].astype(np.float64), weights=arrays[3].astype(np.float64)))
    model.set_base_rate(baseline_rate)
    zero_q = q_train[arrays[1]].sum(axis=1)==0
    print(name,"training events with all-zero Q:",
          int(np.sum(arrays[3][zero_q],dtype=np.float64)),flush=True)
    optimizer = make_optimizer(model,args.learning_rate,args.embedding_lr)
    rng = np.random.RandomState(args.seed)
    wmean = float(arrays[-1].mean())
    start = time.time()
    best, best_epoch, best_state, history = -float("inf"),0,None,[]
    for epoch in range(1,args.num_epochs+1):
        model.train()
        perm = rng.permutation(len(y))
        total_loss = 0.
        for lo in range(0,len(y),args.batch_size):
            ix = tensor(perm[lo:lo+args.batch_size],device,torch.long)
            optimizer.zero_grad()
            logits = model(u[ix],i[ix],q_table[i[ix]])
            require_finite(logits,"training logits")
            weighted = weighted_bce(logits,y[ix],n[ix])
            require_finite(weighted,"training weighted BCE")
            if epoch == 1 and lo == 0:
                # Compare real-batch loss on accelerator with independent NumPy reference.
                idx=perm[lo:lo+args.batch_size]
                for got,expected in zip((u[ix],i[ix],y[ix],n[ix]),(a[idx] for a in arrays)):
                    np.testing.assert_array_equal(got.detach().cpu().numpy(),expected)
                z=logits.detach().cpu().numpy().astype(np.float64)
                t=arrays[2][idx].astype(np.float64)
                w=arrays[3][idx].astype(np.float64)
                ref=w*(t*np.logaddexp(0.,-z)+(1-t)*np.logaddexp(0.,z))
                np.testing.assert_allclose(weighted.detach().cpu().numpy(),ref,rtol=1e-4,atol=1e-5)
                print(name,"first batch logits range",float(z.min()),float(z.max()),
                      "weighted BCE",float(ref.sum()/w.sum()),flush=True)
            # Uniform aggregate-pair sampling; scale by global mean count to
            # keep an unbiased gradient for per-interaction objective.
            (weighted.mean()/wmean).backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            require_finite(norm,"training gradient norm")
            optimizer.step()
            total_loss += float(weighted.detach().sum().cpu())
        for label,param in model.named_parameters():
            require_finite(param,"trained parameter "+label)
        train_bce=total_loss/total_events
        check_epoch_bce(train_bce,entropy_floor)
        scores,_,_ = evaluate(model,data,"valid",model_q,q_table,args,device,baseline_rate=baseline_rate)
        v = scores["overall"]
        monitor = v["auc"] if v["auc"] is not None else -v["bce"]
        history.append(dict(epoch=epoch,train_bce=train_bce,entropy_floor=entropy_floor,
                            valid_auc=v["auc"],valid_acc=v["acc"],valid_bce=v["bce"],
                            valid_true_positive_rate=v["true_positive_rate"],
                            valid_predicted_positive_rate=v["predicted_positive_rate"],
                            valid_prediction_std=v["prediction_std"],valid_bce_gain=v["bce_gain"]))
        print(name,history[-1],flush=True)
        if monitor > best + args.min_delta:
            best,best_epoch = monitor,epoch
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch-best_epoch >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("No finite validation score")
    model.load_state_dict(best_state)
    torch.save(best_state,out/"model.pt")
    csv_write(out/"history.csv",history)
    student_rows, skill_rows, results = [], [], {}
    train_abilities = model.student.weight.detach().sigmoid().cpu().numpy()
    for uid,theta in zip(data["splits"]["train"],train_abilities):
        s = data["students"][uid]
        row = dict(split="train",user_id=uid,support_events=len(s["y"]),calibrated_seen_events=len(s["y"]),
                   query_events=0,cold_support_events=0)
        row.update({k:float(v) for k,v in zip(SKILLS,theta)})
        row.update({"support_"+k:int(v) for k,v in zip(SKILLS,data["q"][s["item"]].sum(axis=0))})
        student_rows.append(row)
    for split in ("valid","test"):
        scores, profiles, predictions = evaluate(model,data,split,model_q,q_table,args,device,details=True,baseline_rate=baseline_rate)
        results[split] = scores
        v = scores["overall"]
        if v["true_positive_rate"] not in (0., 1.) and v["predicted_positive_rate"] in (0., 1.):
            print("WARNING:",name,split,"all predictions on one side of 0.5; inspect AUC, probability spread and BCE gain",flush=True)
        if v["bce_gain"] <= 0.:
            print("WARNING:",name,split,"BCE does not beat the TRAIN-only constant probability baseline",flush=True)
        student_rows.extend(profiles)
        for skill,s in scores["skill"].items():
            skill_rows.append(dict(split=split,skill=skill,**s))
        # Canonical within-student event indices enable exact same-query KT comparison.
        np.savez_compressed(str(out/(split+"_predictions.npz")),**predictions)
        print(name,split,scores["overall"],"seen",scores["seen"],"unseen",scores["unseen"],flush=True)
    csv_write(out/"student_profiles.csv",student_rows)
    # Spread alone is not identification: only count parameters with actual
    # training exposure to the corresponding mask coordinate.
    train_u, train_i, _, train_n = arrays
    skill_audit = []
    train_d = model.difficulty.weight.detach().sigmoid().cpu().numpy()
    for j, skill in enumerate(SKILLS):
        active = q_train[train_i,j].astype(bool)
        users_supported = np.unique(train_u[active])
        items_supported = np.unique(train_i[active])
        skill_audit.append(dict(
            skill=skill, semantic_q=(name=="NeuralCDM-Q"),
            active_training_events=int(np.sum(train_n[active],dtype=np.float64)),
            active_training_pairs=int(active.sum()),
            supported_users=int(len(users_supported)),
            supported_items=int(len(items_supported)),
            ability_std=float(np.std(train_abilities[users_supported,j],dtype=np.float64)) if len(users_supported) else None,
            difficulty_std=float(np.std(train_d[items_supported,j],dtype=np.float64)) if len(items_supported) else None))
    csv_write(out/"skill_identification_audit.csv",skill_audit)
    csv_write(out/"skill_metrics.csv",skill_rows)
    d = model.difficulty.weight.detach().sigmoid().cpu().numpy()
    a = model.discrimination.weight.detach().sigmoid().cpu().numpy()
    with (out/"item_difficulty.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["item_id","catalogue_id","discrimination",*SKILLS])
        for item,cat in enumerate(data["seen"],1):
            writer.writerow([item,int(cat),float(a[item,0]),*[float(d[item,j]) if q_train[item,j] else "" for j in range(len(SKILLS))]])
    json_write(out/"metrics.json",results)
    row = dict(model=name,best_epoch=best_epoch,epochs_run=len(history),
               trainable_parameters=sum(p.numel() for p in model.parameters()),seconds=time.time()-start,
               train_correct_rate=baseline_rate,architecture=NeuralCDM.VERSION)
    for split,r in results.items():
        for group in ("overall","seen","unseen"):
            prefix=split if group=="overall" else split+"_"+group
            row.update({prefix+"_"+k:v for k,v in r[group].items()})
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_config",type=Path,default=ROOT/"configs/data_config.json")
    p.add_argument("--dataset_name",default="yousician_context")
    p.add_argument("--raw_file",type=Path,default=ROOT/"data/yousician_full/yousician_ukulele.json")
    p.add_argument("--output_dir",type=Path)
    p.add_argument("--fold",type=int,default=0)
    p.add_argument("--seed",type=int,default=3407)
    p.add_argument("--subset_seed",type=int,default=1024)
    p.add_argument("--train_students",type=int,default=100,help="0 = full original train split")
    p.add_argument("--valid_students",type=int,default=5,help="0 = full original validation split")
    p.add_argument("--test_students",type=int,default=5,help="0 = full original test split")
    p.add_argument("--num_epochs",type=int,default=100)
    p.add_argument("--patience",type=int,default=20)
    p.add_argument("--min_delta",type=float,default=.0001)
    p.add_argument("--batch_size",type=int,default=2048)
    p.add_argument("--learning_rate",type=float,default=.001)
    p.add_argument("--embedding_lr",type=float,default=.01)
    p.add_argument("--hidden1",type=int,default=512)
    p.add_argument("--hidden2",type=int,default=256)
    p.add_argument("--support_fraction",type=float,default=.3)
    p.add_argument("--calibration_steps",type=int,default=60)
    p.add_argument("--calibration_lr",type=float,default=.05)
    p.add_argument("--calibration_l2",type=float,default=.001)
    p.add_argument("--stretch_min",type=int,default=2)
    p.add_argument("--shift_min",type=int,default=1)
    p.add_argument("--shift_hand_span",type=int,default=3)
    p.add_argument("--chord_db",type=Path)
    p.add_argument("--device",choices=("auto","cuda","cpu"),default="auto")
    p.add_argument("--preflight_only",action="store_true",help="Run device numerical checks without data loading")
    p.add_argument("--log_every",type=int,default=10000)
    p.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS))
    args=p.parse_args()
    if (not 0 < args.support_fraction < 1 or min(args.batch_size,args.num_epochs,args.patience,
            args.hidden1,args.hidden2,args.calibration_steps,args.stretch_min,args.shift_min,args.shift_hand_span) < 1
            or min(args.train_students,args.valid_students,args.test_students,args.log_every,args.calibration_l2,args.min_delta)<0
            or min(args.learning_rate,args.embedding_lr,args.calibration_lr)<=0 or len(set(args.models))!=len(args.models)):
        p.error("Invalid experiment parameters")
    device=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    print("PyTorch",torch.__version__,"CUDA build",torch.version.cuda,"device",device,flush=True)
    if device.type=="cuda":
        print("GPU:",torch.cuda.get_device_name(0),"capability:",torch.cuda.get_device_capability(0),flush=True)
    device_preflight(device)
    if args.preflight_only:
        return
    if args.output_dir is None:
        stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output_dir=ROOT/"examples/results"/("neural_cdm_b_train%d_fold%d_seed%d_%s"%(args.train_students,args.fold,args.seed,stamp))
    out=args.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=False)
    print("New run:",out,"Device:",device,flush=True)
    config=json.loads(args.data_config.read_text())[args.dataset_name]
    data=prepare(config,args.fold,(args.train_students,args.valid_students,args.test_students),
                 args.subset_seed,ROOT/"examples",args.raw_file,stream_records,args.support_fraction,
                 args.stretch_min,args.shift_min,args.shift_hand_span,args.chord_db,args.log_every)
    arrays=training_arrays(data)
    protocol=dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                  skills=SKILLS,skill_version=VERSION,skill_config=asdict(data["config"]),
                  prepared_root=data["root"],splits=data["splits"],invalid_raw_records=data["invalid"],
                  item_identity="canonical pre+cur six fields + raw adjacency; training-only embedding map",
                  unknown_q_policy="conservative masked Q positive only; All uses literal 9 ones",
                  calibration="nearest full chronological session boundary to requested fraction; seen support only; frozen item and MLP; user prior plus L2",
                  cold_item="fixed mean trained logits per active skill and mean discrimination; no held-out difficulty fitting",
                  architecture=NeuralCDM.VERSION,
                  training="exact weighted static BCE; train prevalence intercept; bounded positive tanh MLP plus monotone direct mean margin; separate embedding learning rate; grad clipping 5; no dropout",
                  monitor="validation query overall AUC, fallback negative BCE if one class",
                  train_items=len(data["seen"]),catalogue_items=len(data["keys"]),
                  train_pairs=len(arrays[0]),train_events=int(arrays[-1].sum()),
                  partitions={})
    for split,uids in data["splits"].items():
        rows=[]
        for uid in uids:
            s=data["students"][uid]
            end=len(s["y"]) if split=="train" else s["support_end"]
            rows.append(dict(user_id=uid,events=len(s["y"]),support_end=end,
                             query_events=len(s["y"])-end if end is not None else 0,
                             support_seen=int((s["id"][:end]>0).sum()) if end is not None else 0,
                             status="eligible" if end is not None else "excluded_single_session"))
        protocol["partitions"][split]=rows
        print(split,len(uids),"students",sum(r["events"] for r in rows),"events",
              sum(r["query_events"] for r in rows),"query events",flush=True)
        if split!="train" and not sum(r["query_events"] for r in rows):
            raise ValueError("No query events in "+split)
    json_write(out/"protocol.json",protocol)
    with gzip.open(out/"item_catalogue.jsonl.gz","wt",encoding="utf-8") as f:
        for j,key in enumerate(data["keys"]):
            f.write(json.dumps(dict(catalogue_id=j,item_id=int(data["train_id"][j]),key=key,
                                    q=data["q"][j].tolist(),known=data["known"][j].tolist()))+"\n")
    summaries=[]
    for name in args.models:
        dest=out/name
        dest.mkdir()
        summaries.append(train_model(name,data,arrays,args,dest,device))
        csv_write(out/"summary.csv",summaries)
    print("DONE:",out,flush=True)


if __name__=="__main__":
    main()
