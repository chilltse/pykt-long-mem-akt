"""Four RGCN context variants on one preprocessed nine-field Yousician fold."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from compare_encoder_baselines import (
    batch_count, field_batch_loss, forward_field_batch, git_identity, score,
    train_logged, write,
)
from pykt.benchmark.context_rgcn_data import (
    VARIANTS, VIEWS, common_group, encode_field, fit_pilot, identity,
    load_pilot, view_encoding,
)
from pykt.datasets.student_block_dataset import StudentBlockDataset, collate_student_blocks
from pykt.models.akt_encoder_baselines import AKTEncoderBaseline
from pykt.models.akt_context_rgcn import AKTContextTransitionRGCN
from pykt.utils import set_seed


def graph_from_encoding(encoding):
    """Construct graph solely from the sampled training question dictionary."""
    fields = encoding["graph_fields"]
    graph = torch.zeros(len(encoding["questions"]) + 1, len(fields), dtype=torch.long)
    seen = set()
    for key, pid in encoding["questions"].items():
        tokens = key.split("|")
        if len(tokens) != len(fields) or pid in seen or not 1 <= pid < len(graph):
            raise ValueError("Invalid sampled question vocabulary")
        seen.add(pid)
        graph[pid] = torch.tensor([encode_field(m, None if x == "missing" else x)
                                   for m, x in zip(fields, tokens)])
    if len(seen) != len(graph) - 1:
        raise ValueError("Graph does not cover sampled training question vocabulary")
    return graph


def encode_view(students, vocab, qmaps, groups, variant):
    """Same events and ordering; only input view and PID identity change."""
    cols, graph_cols = VIEWS[variant]
    encoding = view_encoding(vocab, qmaps, variant)
    fields, questions = encoding["fields"], encoding["questions"]
    result = {}
    for uid, events in students.items():
        attrs, pids, responses = [], [], []
        for row, _, response in events:
            if len(row) != 9 or response not in (0, 1):
                raise ValueError(f"Invalid event for {uid}")
            attrs.append([encode_field(m, row[i]) for m, i in zip(fields, cols)])
            pids.append(questions.get(identity(row[i] for i in graph_cols), 0))
            responses.append(response)
        result[uid] = dict(attrs=torch.tensor(attrs, dtype=torch.long),
                           pid=torch.tensor(pids, dtype=torch.long),
                           response=torch.tensor(responses, dtype=torch.long),
                           common_group=groups[uid])
    return result, encoding


def make_loaders(students, splits, args):
    return tuple(
        DataLoader(StudentBlockDataset(students, splits[key], args.block_size,
                                      args.cache_blocks, shuffle=key == "train", seed=args.seed),
                   batch_size=args.batch_size if key == "train" else None,
                   collate_fn=collate_student_blocks if key == "train" else None,
                   num_workers=0)
        for key in ("train", "valid", "test")
    )


def make_model(variant, encoding, graph, args, device):
    params = dict(field_sizes=[len(m)+3 for m in encoding["fields"]],
                  n_pid=len(encoding["questions"]), d_model=args.d_model,
                  d_ff=args.d_ff, n_blocks=args.n_blocks, num_attn_heads=args.num_attn_heads,
                  field_dim=args.field_dim, drift=args.drift, dropout=args.dropout,
                  l2=args.l2, seq_len=args.seq_len)
    if variant in ("rgcn_6", "rgcn_9"):
        # Existing baseline architecture; distinct field relations and tables.
        model = AKTEncoderBaseline(variant="rgcn", graph=graph,
                                   rgcn_hidden=args.rgcn_hidden, **params)
    else:
        directions = ("pre",) if variant == "rgcn_3_pre" else ("pre", "next")
        model = AKTContextTransitionRGCN(
            graph=graph, directions=directions, rgcn_hidden=args.rgcn_hidden,
            boundary_ids=[m["inf"] for m in encoding["graph_fields"]], **params)
    return model.to(device), params


@torch.no_grad()
def evaluate_common(model, loader):
    """All models use exactly the same full-context novelty groups."""
    model.eval()
    ys, ps, groups = [], [], []
    for batch in loader:
        pred, y, _ = forward_field_batch(model, batch)
        selected = batch["loss_mask"] & (batch["response"] != -1)
        ys.append(y.cpu().numpy())
        ps.append(pred.cpu().numpy())
        groups.append(batch["common_group"][selected].cpu().numpy())
    if not ys:
        raise ValueError("Empty evaluation set")
    y, p, g = map(np.concatenate, (ys, ps, groups))
    return dict(overall=score(y,p), seen_context=score(y[g==0],p[g==0]),
                unseen_context=score(y[g!=0],p[g!=0]),
                novel_combination=score(y[g==1],p[g==1]),
                unknown_field=score(y[g==2],p[g==2]))


def self_test(device):
    """Exercise the real AKT backbone, both drift modes, masks and relation paths."""
    from types import SimpleNamespace
    def event(pre, cur, nxt, response):
        attrs = [*pre, *cur, *nxt]
        return attrs, identity(attrs), response
    a, b, c = ["a","x","10"], ["b","y","30"], ["c","x","50"]
    inf = ["inf"] * 3
    students = {"train": [event(inf,a,b,1),event(a,b,a,0),event(b,a,inf,1)],
                "held": [event(inf,c,a,0),event(c,a,inf,1)]}
    vocab, qmaps = fit_pilot(students, ["train"])
    groups = {uid:torch.tensor([common_group(row,vocab,qmaps) for row,_,_ in events])
              for uid,events in students.items()}
    assert "c" not in vocab[0]
    assert groups["held"][0] == 2
    args = SimpleNamespace(d_model=16, d_ff=32, n_blocks=1, num_attn_heads=2,
                           field_dim=4, rgcn_hidden=4, seq_len=4, dropout=0., l2=1e-5)
    for drift in ("none", "response"):
        args.drift = drift
        for variant in VARIANTS:
            encoded, enc = encode_view(students,vocab,qmaps,groups,variant)
            graph = graph_from_encoding(enc)
            model, _ = make_model(variant,enc,graph,args,device)
            blocks = []
            for uid, events in encoded.items():
                blocks.append(dict(events, loss_mask=torch.ones(len(events["response"]),dtype=torch.bool),uid=uid))
            batch = collate_student_blocks(blocks)
            loss = field_batch_loss(model,batch)
            assert torch.isfinite(loss)
            loss.backward()
            if variant.startswith("rgcn_3"):
                for relation in model.transition.values():
                    assert relation.weight.grad is not None
                    assert torch.isfinite(relation.weight.grad).all()
            model.eval()
            with torch.no_grad():
                original, labels, _ = forward_field_batch(model,batch)
                changed = dict(batch, response=batch["response"].clone())
                changed["response"][0,1] = 1
                after, _, _ = forward_field_batch(model,changed)
                assert len(original) == len(labels) == 5
                # Current response must not change its own or previous prediction.
                assert torch.allclose(original[:2],after[:2],atol=1e-6)
                if variant.startswith("rgcn_3"):
                    attrs = batch["attrs"].to(device)
                    pid = batch["pid"].to(device)
                    role = model.has_neighbour(attrs[..., :3])
                    assert not bool(role[0,0])
                    assert bool(role[0,1])
                    if variant == "rgcn_3_pre_next":
                        assert not bool(model.has_neighbour(attrs[...,6:9])[0,2])
                    assert graph.shape[1] == 3
            print(f"PASS {variant} drift={drift} loss={loss.item():.5f}",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self_test", action="store_true")
    p.add_argument("--data_config",type=Path,default=ROOT/"configs/data_config.json")
    p.add_argument("--dataset_name",default="yousician_context")
    p.add_argument("--output_dir",type=Path,default=Path("context_rgcn_train30"))
    p.add_argument("--models",nargs="+",choices=VARIANTS,default=list(VARIANTS))
    p.add_argument("--fold",type=int,default=0)
    p.add_argument("--seed",type=int,default=3407)
    p.add_argument("--subset_seed",type=int,default=1024)
    p.add_argument("--train_students",type=int,default=30)
    p.add_argument("--valid_students",type=int,default=5,help="0 = full holdout")
    p.add_argument("--test_students",type=int,default=5,help="0 = full holdout")
    p.add_argument("--num_epochs",type=int,default=3)
    p.add_argument("--batch_size",type=int,default=8)
    p.add_argument("--d_model",type=int,default=256)
    p.add_argument("--d_ff",type=int,default=512)
    p.add_argument("--n_blocks",type=int,default=4)
    p.add_argument("--num_attn_heads",type=int,default=8)
    p.add_argument("--field_dim",type=int,default=32)
    p.add_argument("--rgcn_hidden",type=int,default=32)
    p.add_argument("--drift",choices=["none","shared","response"],default="response")
    p.add_argument("--dropout",type=float,default=.2)
    p.add_argument("--l2",type=float,default=1e-5)
    p.add_argument("--learning_rate",type=float,default=1e-4)
    p.add_argument("--block_size",type=int,default=128)
    p.add_argument("--cache_blocks",type=int,default=1)
    p.add_argument("--seq_len",type=int,default=128)
    p.add_argument("--log_every",type=int,default=50)
    p.add_argument("--require_cuda",action="store_true")
    args = p.parse_args()
    if args.require_cuda and not torch.cuda.is_available():
        p.error("CUDA requested but unavailable")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.self_test:
        self_test(device)
        return
    if min(args.num_epochs,args.batch_size,args.log_every,args.block_size,args.seq_len,
           args.rgcn_hidden,args.train_students) < 1 or min(args.valid_students,args.test_students,args.cache_blocks) < 0:
        p.error("Invalid size/cap")
    if args.cache_blocks * args.block_size < args.seq_len:
        p.error("Replay cache must cover seq_len, matching existing benchmark")
    if len(set(args.models)) != len(args.models):
        p.error("Duplicate model names")
    config = json.loads(args.data_config.read_text())[args.dataset_name]
    print("Selecting students from prepared fold, streaming student sequences ...",flush=True)
    students, splits, source = load_pilot(config,args.fold,args.train_students,args.valid_students,
                                         args.test_students,args.subset_seed,ROOT/"examples")
    print("Fitting shared vocabulary and three question identity views on TRAIN SUBSET ONLY ...",flush=True)
    vocab,qmaps = fit_pilot(students,splits["train"])
    groups = {uid:torch.tensor([common_group(row,vocab,qmaps) for row,_,_ in events], dtype=torch.long)
              for uid,events in students.items()}
    out = args.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    protocol = dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()
                          if k not in ("models","output_dir","log_every","self_test")},
                    students=splits, source=str(source), git=git_identity(),
                    events={k:sum(len(students[u]) for u in v) for k,v in splits.items()},
                    shared_field_sizes=[len(m)+3 for m in vocab],
                    question_counts={k:len(m) for k,m in qmaps.items()},
                    evaluation_group="common_full_nine_context")
    path = out/"protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Output directory belongs to a different protocol")
    write(path,protocol)
    for k,ids in splits.items():
        print(f"{k}: {len(ids)} students / {protocol['events'][k]} events",flush=True)
    print(f"Question counts: {protocol['question_counts']}; device={device}",flush=True)
    for variant in args.models:
        dest = out/variant
        dest.mkdir(exist_ok=False)
        encoded,encoding = encode_view(students,vocab,qmaps,groups,variant)
        graph = graph_from_encoding(encoding)
        loaders = make_loaders(encoded,splits,args)
        train,valid,test = loaders
        set_seed(args.seed)
        train.dataset.epoch = 0
        model,params = make_model(variant,encoding,graph,args,device)
        opt = torch.optim.Adam(model.parameters(),lr=args.learning_rate)
        write(dest/"encoding.json",encoding)
        write(dest/"model_params.json",params)
        def report(message):
            line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [{variant}] {message}"
            print(line,flush=True)
            with (dest/"train.log").open("a") as stream:
                stream.write(line+"\n")
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        report(f"START fields={len(encoding['fields'])} graph_fields={graph.shape[1]} "
               f"graph_questions={graph.shape[0]-1} trainable_params={n_params}")
        start = time.monotonic()
        best_epoch,history = train_logged(model,train,valid,opt,args,dest,report)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.monotonic()-start
        model.load_state_dict(torch.load(dest/"qid_model.ckpt",map_location=device,weights_only=True))
        m = dict(model=variant,best_epoch=best_epoch,training_seconds=seconds,
                 trainable_parameters=n_params,graph_questions=graph.shape[0]-1,
                 graph_fields=graph.shape[1],input_fields=len(encoding["fields"]),
                 validation=evaluate_common(model,valid),test=evaluate_common(model,test))
        write(dest/"metrics.json",m)
        report(f"DONE val_auc={m['validation']['overall']['auc']} test_auc={m['test']['overall']['auc']} "
               f"test_acc={m['test']['overall']['accuracy']} seconds={seconds:.1f}")
        del model,opt,loaders,train,valid,test,encoded
        if device.type == "cuda":
            torch.cuda.empty_cache()
        rows = []
        for name in VARIANTS:
            mp = out/name/"metrics.json"
            if not mp.exists():
                continue
            v = json.loads(mp.read_text())
            rows.append(dict(model=name,input_fields=v["input_fields"],graph_fields=v["graph_fields"],
                             graph_questions=v["graph_questions"],best_epoch=v["best_epoch"],
                             valid_auc=v["validation"]["overall"]["auc"],test_auc=v["test"]["overall"]["auc"],
                             test_acc=v["test"]["overall"]["accuracy"],
                             test_bce=v["test"]["overall"]["bce"],
                             common_unseen_auc=v["test"]["unseen_context"]["auc"],
                             common_novel_auc=v["test"]["novel_combination"]["auc"],
                             trainable_parameters=v["trainable_parameters"],seconds=v["training_seconds"]))
        with (out/"comparison.csv").open("w",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("Results:",out/"comparison.csv",flush=True)


if __name__ == "__main__":
    main()
