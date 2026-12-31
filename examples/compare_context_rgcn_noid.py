"""Paired ID/NoID context RGCN ablation, trained with pyKT-style early stopping.

NoID removes learned question-ID embeddings from the RGCN base encoder only.
The default response drift is unchanged for both arms, including PID scalars.
The _noid_nodrift arm removes both the learned question-ID vector and PID
scalar/difficulty heads; _noid with response drift already implements an
AKT-style zero-initialized scalar, not a new independent ID embedding.
"""
import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from compare_context_rgcn import (
    ROOT, VARIANTS as BASE_VARIANTS, graph_from_encoding, encode_view,
    make_loaders, evaluate_common, common_group, fit_pilot, load_pilot,
    identity, collate_student_blocks, set_seed,
)
from compare_encoder_baselines import (
    field_batch_loss, forward_field_batch, git_identity, train_logged, write,
)
from pykt.models.akt_encoder_baselines import AKTEncoderBaseline
from pykt.models.akt_context_rgcn import AKTContextTransitionRGCN

LEGACY_VARIANTS = tuple(name for base in BASE_VARIANTS for name in (base, base + "_noid"))
CONTEXT_VARIANTS = (*BASE_VARIANTS, "rgcn_3_cur", "rgcn_3_next")
VARIANTS = tuple(name for base in CONTEXT_VARIANTS
                 for name in (base, base + "_noid", base + "_noid_nodrift"))
DIRECTIONS = {"rgcn_3_cur": (), "rgcn_3_pre": ("pre",),
              "rgcn_3_next": ("next",), "rgcn_3_pre_next": ("pre", "next")}


def base_variant(variant):
    for suffix in ("_nodrift", "_noid"):
        if variant.endswith(suffix):
            variant = variant[:-len(suffix)]
    return variant


def uses_id(variant):
    return variant == base_variant(variant)


def effective_drift(variant, drift):
    return "none" if variant.endswith("_nodrift") else drift


def make_model(variant, encoding, graph, args, device):
    params = dict(field_sizes=[len(m)+3 for m in encoding["fields"]],
                  n_pid=len(encoding["questions"]), d_model=args.d_model,
                  d_ff=args.d_ff, n_blocks=args.n_blocks, num_attn_heads=args.num_attn_heads,
                  field_dim=args.field_dim, drift=effective_drift(variant, args.drift), dropout=args.dropout,
                  l2=args.l2, seq_len=args.seq_len)
    base = base_variant(variant)
    use_id = uses_id(variant)
    rank = getattr(args, "transition_rank", 0)
    if rank:
        if base not in DIRECTIONS or not DIRECTIONS[base]:
            raise ValueError("Low-rank mode requires a transition-based RGCN")
        # Record in model_params.json only for low-rank runs; old dense
        # checkpoints keep their exact previous metadata and state keys.
        params["transition_rank"] = rank
    if base in ("rgcn_6", "rgcn_9"):
        # Existing baseline architecture; distinct field relations and tables.
        model = AKTEncoderBaseline(variant="rgcn" if use_id else "rgcn_noid", graph=graph,
                                   rgcn_hidden=args.rgcn_hidden, **params)
    else:
        directions = DIRECTIONS[base]
        model = AKTContextTransitionRGCN(
            graph=graph, directions=directions, rgcn_hidden=args.rgcn_hidden, use_question_id=use_id,
            boundary_ids=[m["inf"] for m in encoding["graph_fields"]], **params)
    return model.to(device), params


def self_test(device, transition_rank=0):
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
                           field_dim=4, rgcn_hidden=4, seq_len=4, dropout=0., l2=1e-5,
                           transition_rank=transition_rank)
    for drift in ("none", "response"):
        args.drift = drift
        for variant in VARIANTS:
            if transition_rank and base_variant(variant) not in (
                    "rgcn_3_pre", "rgcn_3_pre_next", "rgcn_3_next"):
                continue
            encoded, enc = encode_view(students,vocab,qmaps,groups,base_variant(variant))
            graph = graph_from_encoding(enc)
            model, _ = make_model(variant,enc,graph,args,device)
            assert model.base_encoder.use_question_id == uses_id(variant)
            assert (model.base_encoder.question is not None) == uses_id(variant)
            actual_drift = effective_drift(variant, drift)
            assert hasattr(model, "question_scalar") == (actual_drift != "none")
            if actual_drift != "none":
                assert torch.count_nonzero(model.question_scalar.weight) == 0
            blocks = []
            for uid, events in encoded.items():
                blocks.append(dict(events, loss_mask=torch.ones(len(events["response"]),dtype=torch.bool),uid=uid))
            batch = collate_student_blocks(blocks)
            loss = field_batch_loss(model,batch)
            assert torch.isfinite(loss)
            loss.backward()
            if variant.startswith("rgcn_3"):
                for relation in model.transition.values():
                    for parameter in relation.parameters():
                        assert parameter.grad is not None
                        assert torch.isfinite(parameter.grad).all()
                    if transition_rank:
                        assert isinstance(relation, torch.nn.Sequential)
                        down, up = relation
                        d = args.d_model
                        assert sum(p.numel() for p in relation.parameters()) == 2 * d * transition_rank
                        x = torch.randn(2, d, device=device)
                        with torch.no_grad():
                            assert torch.allclose(relation(x), x @ (up.weight @ down.weight).T,
                                                  atol=1e-6, rtol=1e-5)
                    else:
                        assert isinstance(relation, torch.nn.Linear)
            model.eval()
            with torch.no_grad():
                original, labels, _ = forward_field_batch(model,batch)
                changed = dict(batch, response=batch["response"].clone())
                changed["response"][0,1] = 1
                after, _, _ = forward_field_batch(model,changed)
                assert len(original) == len(labels) == 5
                # Current response must not change its own or previous prediction.
                assert torch.allclose(original[:2],after[:2],atol=1e-6)
                if not uses_id(variant):
                    attrs = batch["attrs"].to(device)
                    pid = batch["pid"].to(device)
                    cur = (attrs[...,model.current_start:model.current_start + 3]
                           if variant.startswith("rgcn_3") else attrs)
                    assert torch.allclose(model.base_encoder(cur,pid),
                                          model.base_encoder(cur,torch.zeros_like(pid)),atol=1e-6)
                    if actual_drift == "none":
                        assert torch.allclose(model.encode_question(attrs,pid)[0],
                                              model.encode_question(attrs,torch.zeros_like(pid))[0],atol=1e-6)
                if variant.startswith("rgcn_3"):
                    attrs = batch["attrs"].to(device)
                    pid = batch["pid"].to(device)
                    if "pre" in model.directions:
                        role = model.has_neighbour(attrs[..., :3])
                        assert not bool(role[0,0])
                        assert bool(role[0,1])
                    if "next" in model.directions:
                        start = model.current_start + 3
                        assert not bool(model.has_neighbour(attrs[...,start:start+3])[0,2])
                    assert graph.shape[1] == 3
            print(f"PASS {variant} drift={drift} loss={loss.item():.5f}",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self_test", action="store_true")
    p.add_argument("--data_config",type=Path,default=ROOT/"configs/data_config.json")
    p.add_argument("--dataset_name",default="yousician_context")
    p.add_argument("--output_dir",type=Path,default=None,help="New directory only; default is a unique timestamped results directory")
    p.add_argument("--models",nargs="+",choices=VARIANTS,default=list(LEGACY_VARIANTS))
    p.add_argument("--fold",type=int,default=0)
    p.add_argument("--seed",type=int,default=3407)
    p.add_argument("--subset_seed",type=int,default=1024)
    p.add_argument("--train_students",type=int,default=30,help="0 = full original training split")
    p.add_argument("--valid_students",type=int,default=5,help="0 = full holdout")
    p.add_argument("--test_students",type=int,default=5,help="0 = full holdout")
    p.add_argument("--num_epochs",type=int,default=200,help="Maximum epochs; stop sooner using existing pyKT validation AUC early stopping")
    p.add_argument("--batch_size",type=int,default=8)
    p.add_argument("--d_model",type=int,default=256)
    p.add_argument("--d_ff",type=int,default=512)
    p.add_argument("--n_blocks",type=int,default=4)
    p.add_argument("--num_attn_heads",type=int,default=8)
    p.add_argument("--field_dim",type=int,default=32)
    p.add_argument("--rgcn_hidden",type=int,default=32)
    p.add_argument("--transition_rank", type=int, default=0,
                   help="0 = original dense transitions; positive k = independent rank-k maps")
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
    if args.transition_rank < 0 or args.transition_rank > args.d_model:
        p.error("transition_rank must be in [0, d_model]")
    if args.self_test:
        toy_rank = min(args.transition_rank, 8)
        print(f"Self-test uses toy d_model=16, transition_rank={toy_rank}", flush=True)
        self_test(device, transition_rank=toy_rank)
        return
    if args.transition_rank and any(base_variant(v) not in DIRECTIONS or
                                    not DIRECTIONS[base_variant(v)] for v in args.models):
        p.error("Low-rank mode requires transition-based models (pre, next, pre_next)")
    if min(args.num_epochs,args.batch_size,args.log_every,args.block_size,args.seq_len,
           args.rgcn_hidden) < 1 or min(args.train_students,args.valid_students,args.test_students,args.cache_blocks) < 0:
        p.error("Invalid size/cap")
    if args.cache_blocks * args.block_size < args.seq_len:
        p.error("Replay cache must cover seq_len, matching existing benchmark")
    if len(set(args.models)) != len(args.models):
        p.error("Duplicate model names")
    if args.num_epochs < 11:
        print("WARNING: cap below 11 epochs may prevent the 10-epoch early-stop criterion from firing",flush=True)
    # Reserve a fresh run directory before loading data; no existing output can be overwritten.
    if args.output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        rank_tag = f"_rank{args.transition_rank}" if args.transition_rank else ""
        args.output_dir = Path("results") / f"context_rgcn_id_noid_train{args.train_students}{rank_tag}_fold{args.fold}_seed{args.seed}_{stamp}"
    out = args.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=False)
    print(f"New run directory: {out}",flush=True)
    config = json.loads(args.data_config.read_text())[args.dataset_name]
    print("Selecting students from prepared fold, streaming student sequences ...",flush=True)
    students, splits, source = load_pilot(config,args.fold,args.train_students,args.valid_students,
                                         args.test_students,args.subset_seed,ROOT/"examples")
    print("Fitting shared vocabulary and three question identity views on TRAIN SUBSET ONLY ...",flush=True)
    vocab,qmaps = fit_pilot(students,splits["train"])
    groups = {uid:torch.tensor([common_group(row,vocab,qmaps) for row,_,_ in events], dtype=torch.long)
              for uid,events in students.items()}
    protocol = dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()
                          if k not in ("models","output_dir","log_every","self_test")},
                    students=splits, source=str(source), git=git_identity(),
                    events={k:sum(len(students[u]) for u in v) for k,v in splits.items()},
                    shared_field_sizes=[len(m)+3 for m in vocab],
                    question_counts={k:len(m) for k,m in qmaps.items()},
                    evaluation_group="common_full_nine_context",
                    model_order=args.models,
                    early_stopping=dict(min_delta=0.001,patience=10,monitor="valid_auc",
                                        max_epochs=args.num_epochs),
                    noid_scope="per_model",
                    model_drift={name:effective_drift(name,args.drift) for name in args.models})
    path = out/"protocol.json"
    write(path,protocol)
    for k,ids in splits.items():
        print(f"{k}: {len(ids)} students / {protocol['events'][k]} events",flush=True)
    print(f"Question counts: {protocol['question_counts']}; device={device}",flush=True)
    for variant in args.models:
        dest = out/variant
        dest.mkdir(exist_ok=False)
        encoded,encoding = encode_view(students,vocab,qmaps,groups,base_variant(variant))
        graph = graph_from_encoding(encoding)
        loaders = make_loaders(encoded,splits,args)
        train,valid,test = loaders
        set_seed(args.seed)
        train.dataset.epoch = 0
        model,params = make_model(variant,encoding,graph,args,device)
        opt = torch.optim.Adam(model.parameters(),lr=args.learning_rate)
        write(dest/"encoding.json",encoding)
        write(dest/"model_params.json",dict(params, rgcn_hidden=args.rgcn_hidden,
                                            use_question_id=uses_id(variant), context_variant=base_variant(variant)))
        def report(message):
            line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [{variant}] {message}"
            print(line,flush=True)
            with (dest/"train.log").open("a") as stream:
                stream.write(line+"\n")
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        report(f"START fields={len(encoding['fields'])} graph_fields={graph.shape[1]} "
               f"graph_questions={graph.shape[0]-1} trainable_params={n_params}")
        report(f"question_id={uses_id(variant)} drift={params['drift']} transition_rank={args.transition_rank}; "
               f"max_epochs={args.num_epochs} patience=10 min_delta=0.001")
        start = time.monotonic()
        best_epoch,history = train_logged(model,train,valid,opt,args,dest,report)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.monotonic()-start
        model.load_state_dict(torch.load(dest/"qid_model.ckpt",map_location=device,weights_only=True))
        epochs_run = len(history)
        stop_reason = "early_stopping" if epochs_run-best_epoch >= 10 else "max_epochs"
        m = dict(model=variant,context_variant=base_variant(variant),use_question_id=uses_id(variant),
                 drift=params["drift"],transition_rank=args.transition_rank,best_epoch=best_epoch,epochs_run=epochs_run,stop_reason=stop_reason,
                 training_seconds=seconds,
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
            rows.append(dict(model=name,context_variant=v["context_variant"],use_question_id=v["use_question_id"],
                             drift=v["drift"],transition_rank=v.get("transition_rank",0),input_fields=v["input_fields"],graph_fields=v["graph_fields"],
                             graph_questions=v["graph_questions"],best_epoch=v["best_epoch"],
                             epochs_run=v["epochs_run"],stop_reason=v["stop_reason"],
                             valid_auc=v["validation"]["overall"]["auc"],test_auc=v["test"]["overall"]["auc"],
                             test_acc=v["test"]["overall"]["accuracy"],
                             test_bce=v["test"]["overall"]["bce"],
                             common_seen_auc=v["test"]["seen_context"]["auc"],
                             common_seen_events=v["test"]["seen_context"]["events"],
                             common_unseen_auc=v["test"]["unseen_context"]["auc"],
                             common_unseen_events=v["test"]["unseen_context"]["events"],
                             common_novel_auc=v["test"]["novel_combination"]["auc"],
                             common_novel_events=v["test"]["novel_combination"]["events"],
                             common_unknown_field_auc=v["test"]["unknown_field"]["auc"],
                             common_unknown_field_events=v["test"]["unknown_field"]["events"],
                             trainable_parameters=v["trainable_parameters"],seconds=v["training_seconds"]))
        # Atomic replacement of the current run's own summary only.
        summary_tmp = out/"comparison.csv.tmp"
        with summary_tmp.open("w",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary_tmp.replace(out/"comparison.csv")
    print("Results:",out/"comparison.csv",flush=True)


if __name__ == "__main__":
    main()
