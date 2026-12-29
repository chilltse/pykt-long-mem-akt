"""Quick encoder-only comparison on an existing prepared Yousician/PianoKT fold."""
import argparse
import csv
import json
import math
import random
import sys
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from pykt.datasets.student_block_dataset import init_student_loaders
from pykt.models.akt_fmkc import AKTFMKC
from pykt.models.akt_encoder_baselines import AKTEncoderBaseline, training_graph
from pykt.utils import set_seed

MODELS = ("fmkc", "fmkc_full", "sum", "nonlinear", "rgcn", "rgcn_noid")


def forward_field_batch(model, data):
    """Branch-independent FMKC adapter; preserve right-padding sentinel -1."""
    device = next(model.parameters()).device
    batch = {key:(data[key].unsqueeze(0) if data["response"].ndim == 1 else data[key]).to(device)
             for key in ("attrs", "response", "pid", "loss_mask")}
    selected = batch["loss_mask"].bool() & (batch["response"] != -1)
    pred, reg = model(batch["attrs"], batch["response"], batch["pid"], loss_mask=selected)
    return pred[selected], batch["response"][selected].float(), reg


def field_batch_loss(model, data):
    """Same per-block mean BCE + normalized regularization; ignore padded/replayed events."""
    pred, labels, reg = forward_field_batch(model,data)
    mask = data["loss_mask"].bool() & (data["response"] != -1)
    counts = mask.reshape(-1,mask.shape[-1]).sum(-1).tolist()
    losses = torch.nn.functional.binary_cross_entropy(pred,labels,reduction="none")
    nonempty = [chunk.mean() for chunk in losses.split(counts) if chunk.numel()]
    if not nonempty:
        raise ValueError("No supervised events in this batch")
    return torch.stack(nonempty).mean() + reg / len(nonempty)


def git_identity():
    try:
        return {name: subprocess.check_output(["git","-C",str(ROOT),*args],
                                                stderr=subprocess.DEVNULL,text=True).strip()
                for name,args in (("branch",["rev-parse","--abbrev-ref","HEAD"]),
                                  ("commit",["rev-parse","HEAD"]))}
    except (OSError,subprocess.CalledProcessError):
        return {"branch":None,"commit":None}


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def cap(loader, size, seed):
    if size > 0 and size < len(loader.dataset.ids):
        loader.dataset.ids = sorted(random.Random(seed).sample(loader.dataset.ids, size))


def score(y, p):
    if not len(y):
        return dict(events=0, auc=None, accuracy=None, bce=None)
    clipped = np.clip(p, 1e-7, 1-1e-7)
    return dict(events=len(y), auc=float(roc_auc_score(y,p)) if len(np.unique(y)) == 2 else None,
                accuracy=float(np.mean((p >= .5) == y)),
                bce=float(np.mean(-y*np.log(clipped)-(1-y)*np.log1p(-clipped))))


@torch.no_grad()
def evaluate(model, loader, *, report=None, label="eval", log_every=50, total=None):
    model.eval()
    ys, ps, gids = [], [], []
    for step, batch in enumerate(loader, 1):
        p, y, _ = forward_field_batch(model, batch)
        selected = batch["loss_mask"] & (batch["response"] != -1)
        pid = batch["pid"][selected]
        unknown = (batch["attrs"][selected] == 1).any(dim=-1)
        # 0 seen KC, 1 novel combination of known field values, 2 unknown field
        group = torch.where(unknown, 2, (pid == 0).long())
        ys.append(y.cpu().numpy()); ps.append(p.cpu().numpy()); gids.append(group.numpy())
        if report and (step == 1 or step % log_every == 0 or step == total):
            report(f"{label} batch={step}/{total or '?'}")
    y, p, g = map(np.concatenate, (ys, ps, gids))
    return dict(overall=score(y,p), seen_kc=score(y[g==0],p[g==0]),
                unseen_kc=score(y[g!=0],p[g!=0]),
                novel_combination=score(y[g==1],p[g==1]),
                unknown_field=score(y[g==2],p[g==2]))


def batch_count(loader, block_size):
    blocks = sum(math.ceil(len(loader.dataset.students[u]["response"]) / block_size)
                 for u in loader.dataset.ids)
    return math.ceil(blocks / (loader.batch_size or 1))


def train_logged(model, train, valid, opt, args, dest, report):
    """Shared field loss + original trainer's Adam/clip/checkpoint rules, with progress."""
    history = []
    best_auc, best_epoch = float("-inf"), -1
    total = batch_count(train,args.block_size)
    val_total = batch_count(valid,args.block_size)
    started = time.monotonic()
    optimizer_steps = supervised_events = 0
    for epoch in range(1,args.num_epochs+1):
        epoch_start = time.monotonic()
        report(f"EPOCH {epoch}/{args.num_epochs} START batches={total}")
        model.train()
        running = None
        step = 0
        for step,batch in enumerate(train,1):
            opt.zero_grad(set_to_none=True)
            loss = field_batch_loss(model,batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.0)
            opt.step()
            running = loss.detach() if running is None else running + loss.detach()
            optimizer_steps += 1
            supervised_events += int(batch["loss_mask"].sum())
            if step == 1 or step % args.log_every == 0 or step == total:
                elapsed = time.monotonic()-epoch_start
                eta = elapsed / step * max(0,total-step)
                report(f"EPOCH {epoch}/{args.num_epochs} TRAIN batch={step}/{total} "
                       f"loss={loss.item():.5f} mean_loss={running.item()/step:.5f} "
                       f"elapsed={elapsed:.1f}s eta={eta:.1f}s")
        if not step:
            raise ValueError("Empty training loader")
        train_loss = running.item()/step
        if not math.isfinite(train_loss):
            raise RuntimeError("Nonfinite training loss")
        report(f"EPOCH {epoch} VALIDATION START")
        validation = evaluate(model,valid,report=report,label=f"EPOCH {epoch} VALID",
                              log_every=args.log_every,total=val_total)["overall"]
        auc, acc = validation["auc"], validation["accuracy"]
        if auc is None:
            raise ValueError("Validation set contains only one class; use more validation students")
        if auc > best_auc + 0.001:
            best_auc,best_epoch = auc,epoch
            torch.save(model.state_dict(), dest/"qid_model.ckpt")
            report(f"CHECKPOINT saved epoch={epoch} auc={auc:.6f}")
        row = dict(epoch=epoch,train_loss=train_loss,validation_auc=auc,
                   validation_accuracy=acc,validation_bce=validation["bce"],
                   best_epoch=best_epoch,optimizer_steps=optimizer_steps,
                   supervised_events=supervised_events,elapsed_seconds=time.monotonic()-started)
        history.append(row)
        write(dest/"epoch_metrics.json",history)
        report(f"EPOCH {epoch}/{args.num_epochs} DONE loss={train_loss:.5f} "
               f"val_auc={auc:.6f} val_acc={acc:.6f} best_epoch={best_epoch} "
               f"elapsed={time.monotonic()-epoch_start:.1f}s")
        if epoch-best_epoch >= 10:
            report("EARLY STOP: no sufficient AUC improvement for 10 epochs")
            break
    return best_epoch,history


def make_model(variant, graph, params, hidden, device, nonlinear_hidden=None):
    if variant in ("fmkc","fmkc_full"):
        params = dict(params)
        if variant == "fmkc_full":
            params["field_dim"] = params["d_model"]
        model = AKTFMKC(**params)
    else:
        model = AKTEncoderBaseline(variant=variant, graph=graph, rgcn_hidden=hidden,
                                   nonlinear_hidden=nonlinear_hidden, **params)
    return model.to(device)


def self_test(device):
    """Synthetic shapes, gradient, pad masking, causality, unknown KC forward."""
    params = dict(field_sizes=[5,6,7], n_pid=2, d_model=16, d_ff=32,
                  n_blocks=1, num_attn_heads=2, field_dim=4, drift="none",
                  seq_len=4, dropout=0., final_fc_dim=32)
    graph = torch.tensor([[0,0,0],[3,3,3],[4,4,4]])
    attrs = torch.tensor([[[3,3,3],[4,4,4],[3,4,3],[0,0,0]],
                          [[4,4,4],[3,3,3],[0,0,0],[0,0,0]]])
    pid = torch.tensor([[1,2,0,0],[2,1,0,0]])
    response = torch.tensor([[1,0,1,-1],[0,1,-1,-1]])
    batch = dict(attrs=attrs,pid=pid,response=response,loss_mask=response!=-1)
    for drift in ("none","response"):
        params["drift"] = drift
        for variant in MODELS:
            model = make_model(variant,graph,params,4,device)
            loss = field_batch_loss(model,batch)
            assert torch.isfinite(loss)
            loss.backward()
            if variant in ("sum","nonlinear","rgcn","rgcn_noid"):
                assert any(p.grad is not None and p.grad.abs().sum() > 0
                           for p in model.base_encoder.parameters())
            model.eval()
            with torch.no_grad():
                replay = dict(batch, loss_mask=batch["loss_mask"].clone())
                replay["loss_mask"][0,0] = False
                p_replay, y_replay, _ = forward_field_batch(model,replay)
                assert p_replay.shape == y_replay.shape == (4,)
                assert torch.isfinite(field_batch_loss(model,replay))
                if variant == "rgcn_noid":
                    assert model.base_encoder.question is None
                    z = model.base_encoder(attrs.to(device), pid.to(device))
                    zz = model.base_encoder(attrs.to(device), torch.zeros_like(pid).to(device))
                    assert torch.allclose(z, zz, atol=1e-6), "NoID base encoder depends on PID"
                    assert torch.count_nonzero(z[torch.all(attrs == 0, dim=-1).to(device)]) == 0
                    assert model.base_encoder.q_init.weight.grad is not None
                p, y, _ = forward_field_batch(model,batch)
                changed = dict(batch,response=response.clone())
                changed["response"][0,2] = 0
                q, _, _ = forward_field_batch(model,changed)
                assert p.shape == y.shape == (5,)
                assert torch.allclose(p[:3],q[:3],atol=1e-6)
            print(f"PASS {variant} drift={drift} loss={loss.item():.4f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self_test",action="store_true")
    p.add_argument("--data_config",type=Path)
    p.add_argument("--dataset_name",default="yousician")
    p.add_argument("--output_dir",type=Path,default=Path("encoder_pilot"))
    p.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS))
    p.add_argument("--fold",type=int,default=0)
    p.add_argument("--seed",type=int,default=3407)
    p.add_argument("--num_epochs",type=int,default=3)
    p.add_argument("--batch_size",type=int,default=8)
    p.add_argument("--d_model",type=int,default=256)
    p.add_argument("--d_ff",type=int,default=512)
    p.add_argument("--n_blocks",type=int,default=4)
    p.add_argument("--num_attn_heads",type=int,default=8)
    p.add_argument("--field_dim",type=int,default=32)
    p.add_argument("--rgcn_hidden",type=int,default=32)
    p.add_argument("--nonlinear_hidden",type=int,default=None,help="Default: d_model")
    p.add_argument("--log_every",type=int,default=50,help="Print progress every N batches")
    p.add_argument("--drift",choices=["none","shared","response"],default="response")
    p.add_argument("--dropout",type=float,default=.2)
    p.add_argument("--l2",type=float,default=1e-5)
    p.add_argument("--learning_rate",type=float,default=1e-4)
    p.add_argument("--block_size",type=int,default=128)
    p.add_argument("--cache_blocks",type=int,default=1)
    p.add_argument("--seq_len",type=int,default=128)
    p.add_argument("--valid_students",type=int,default=0,help="0 = full validation set")
    p.add_argument("--test_students",type=int,default=0,help="0 = full test set")
    p.add_argument("--require_cuda",action="store_true")
    a = p.parse_args()
    if a.require_cuda and not torch.cuda.is_available():
        p.error("CUDA requested but unavailable")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.self_test:
        self_test(device); return
    if a.data_config is None:
        p.error("--data_config is required")
    if min(a.num_epochs,a.batch_size,a.rgcn_hidden,a.log_every) < 1 or (a.nonlinear_hidden is not None and a.nonlinear_hidden < 1) or min(a.valid_students,a.test_students) < 0:
        p.error("Invalid epochs, batch, hidden size or holdout cap")
    print(f"Loading {a.dataset_name} prepared fold={a.fold} from {a.data_config.resolve()} ...", flush=True)
    config = json.loads(a.data_config.read_text())[a.dataset_name]
    loaders = init_student_loaders(config,a.fold,block_size=a.block_size,
                                    cache_blocks=a.cache_blocks,seq_len=a.seq_len,
                                    seed=a.seed,batch_size=a.batch_size)
    train,valid,test = loaders
    cap(valid,a.valid_students,1024)
    cap(test,a.test_students,1025)
    split_ids = {name:list(loader.dataset.ids) for name,loader in zip(("train","valid","test"),loaders)}
    graph = None
    if any(v in a.models for v in ("rgcn", "rgcn_noid")):
        print("Building training-only question/skill graph ...", flush=True)
        graph = training_graph(train,config["num_q"],len(config["field_sizes"]))
        print(f"Graph: {graph.shape[0]-1} questions, {graph.shape[1]} field types, "
              f"{(graph.shape[0]-1)*graph.shape[1]} forward edges", flush=True)
    params = dict(field_sizes=config["field_sizes"],n_pid=config["num_q"],d_model=a.d_model,
                  d_ff=a.d_ff,n_blocks=a.n_blocks,num_attn_heads=a.num_attn_heads,field_dim=a.field_dim,
                  drift=a.drift,dropout=a.dropout,l2=a.l2,seq_len=a.seq_len)
    out = a.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    protocol = dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()
                           if k not in ("models","output_dir","log_every")},
                    params=params,students=split_ids,git=git_identity(),
                    events={name:sum(len(loader.dataset.students[u]["response"]) for u in loader.dataset.ids)
                            for name,loader in zip(("train","valid","test"),loaders)})
    protocol_path = out/"protocol.json"
    # Separate output dirs are recommended for concurrent Slurm jobs.
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Output directory belongs to a different protocol")
    write(protocol_path,protocol)
    print(f"Git={protocol['git']}", flush=True)
    print(f"Device={device} models={','.join(a.models)} seed={a.seed} drift={a.drift}", flush=True)
    for name in split_ids:
        print(f"{name}: students={len(split_ids[name])} events={protocol['events'][name]}", flush=True)
    for variant in a.models:
        dest = out/variant
        dest.mkdir(exist_ok=False)
        set_seed(a.seed)
        train.dataset.epoch = 0
        def report(message):
            line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [{variant}] {message}"
            print(line, flush=True)
            with (dest/"train.log").open("a") as stream:
                stream.write(line + "\n")
        model = make_model(variant,graph,params,a.rgcn_hidden,device,a.nonlinear_hidden)
        opt = torch.optim.Adam(model.parameters(),lr=a.learning_rate)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        report(f"START epochs={a.num_epochs} batch_size={a.batch_size} trainable_params={n_params}")
        if variant == "rgcn_noid" and a.drift != "none":
            report("NoID applies only to base encoder; inherited drift still uses PID scalar.")
        start = time.monotonic()
        best_epoch, history = train_logged(model,train,valid,opt,a,dest,report)
        if device.type == "cuda": torch.cuda.synchronize()
        seconds = time.monotonic()-start
        model.load_state_dict(torch.load(dest/"qid_model.ckpt",map_location=device,weights_only=True))
        metrics = dict(model=variant,seed=a.seed,fold=a.fold,drift=a.drift,best_epoch=best_epoch,
                       training_seconds=seconds,actual_field_dim=(a.d_model if variant=="fmkc_full" else a.field_dim),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       validation=evaluate(model,valid,report=report,label="FINAL VALID",
                                           log_every=a.log_every,total=batch_count(valid,a.block_size)),
                       test=evaluate(model,test,report=report,label="TEST",
                                     log_every=a.log_every,total=batch_count(test,a.block_size)))
        write(dest/"metrics.json",metrics); write(dest/"epoch_metrics.json",history)
        report(f"DONE best_epoch={best_epoch} valid_auc={metrics['validation']['overall']['auc']} "
               f"test_auc={metrics['test']['overall']['auc']} test_acc={metrics['test']['overall']['accuracy']} "
               f"training_seconds={seconds:.1f}")
        del model,opt
    records = []
    for variant in MODELS:
        path=out/variant/"metrics.json"
        if path.exists():
            m=json.loads(path.read_text())
            records.append(dict(model=variant,best_epoch=m["best_epoch"],valid_auc=m["validation"]["overall"]["auc"],
                                test_auc=m["test"]["overall"]["auc"],test_acc=m["test"]["overall"]["accuracy"],
                                unseen_auc=m["test"]["unseen_kc"]["auc"],
                                novel_auc=m["test"]["novel_combination"]["auc"],
                                unknown_field_auc=m["test"]["unknown_field"]["auc"],
                                trainable_parameters=m["trainable_parameters"],seconds=m["training_seconds"]))
    if records:
        with (out/"comparison.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
        print("Results:",out/"comparison.csv")


if __name__ == "__main__":
    main()

