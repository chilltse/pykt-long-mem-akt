"""Five-arm conditional/gated edge ablation (all pre+next, NoID).
Rank conditioner: current vs chronological pair. Scalar gates all see
the same chronological pair and remain role-specific. One rank conditioner
is shared across roles in ALL arms. Only the fifth arm ties D/U factors.
Direction changes the value for next, not the chronological gate inputs.
"""
import argparse
import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from compare_context_rgcn import (
    ROOT, graph_from_encoding, encode_view, make_loaders, evaluate_common,
    common_group, fit_pilot, load_pilot, identity, collate_student_blocks, set_seed,
)
from compare_encoder_baselines import field_batch_loss, forward_field_batch, git_identity, train_logged, write
from pykt.models.akt_context_rgcn import AKTContextTransitionRGCN

DESIGNS = (
    "current_cond_gated_next_to_cur",
    "pair_cond_gated_next_to_cur",
    "current_cond_gated_cur_to_next",
    "pair_cond_gated_cur_to_next",
    "shared_pair_cond_gated_cur_to_next",
)
VIEWS = {"pre_next": "rgcn_3_pre_next"}
CONTRASTS = (
    ("current_cond_gated_next_to_cur", "pair_cond_gated_next_to_cur", "conditioning_reverse"),
    ("current_cond_gated_cur_to_next", "pair_cond_gated_cur_to_next", "conditioning_forward"),
    ("current_cond_gated_next_to_cur", "current_cond_gated_cur_to_next", "direction_current"),
    ("pair_cond_gated_next_to_cur", "pair_cond_gated_cur_to_next", "direction_pair"),
    ("pair_cond_gated_cur_to_next", "shared_pair_cond_gated_cur_to_next", "share_factors"),
)


class AKTConditionalDirection(AKTContextTransitionRGCN):
    def __init__(self, *, transition_design, transition_rank, transition_seed, **kwargs):
        super().__init__(**kwargs)
        d = self.response_embedding.embedding_dim
        k = transition_rank
        if transition_design not in DESIGNS or not 1 <= k <= d:
            raise ValueError("Invalid transition design or rank")
        if tuple(self.directions) != ("pre", "next"):
            raise ValueError("All candidates require pre+next")
        self.transition_design = transition_design
        self.transition_rank = k
        self.shared = transition_design.startswith("shared_")
        self.condition_on = "pair" if "pair_cond" in transition_design else "current"
        self.next_direction = "cur_to_next" if transition_design.endswith("cur_to_next") else "next_to_cur"
        self.use_conditional = True
        self.use_gate = True
        self.transition = nn.ModuleDict()
        self.gates = nn.ModuleDict()
        self.conditioners = nn.ModuleDict()

        # All arms start with EXACTLY the same effective W, including both
        # independent roles. Independent factors are separate Parameters.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(
                (int(transition_seed) + 1007) % (2**63))
            down = nn.Linear(d, k, bias=False)
            up = nn.Linear(k, d, bias=False)
            nn.init.uniform_(up.weight, -math.sqrt(3.0 / k), math.sqrt(3.0 / k))
            template = nn.Sequential(down, up)
            for key in ("shared",) if self.shared else self.directions:
                pair = nn.Sequential(nn.Linear(d, k, bias=False),
                                     nn.Linear(k, d, bias=False))
                pair.load_state_dict(template.state_dict())
                self.transition[key] = pair
            # Identical rank-conditioner sharing policy in ALL arms.
            # Pair order is chronological, independent of message direction.
            if self.use_conditional:
                self.conditioners["shared"] = nn.Linear(d if self.condition_on == "current" else 2 * d, k)
                nn.init.zeros_(self.conditioners["shared"].weight)
                nn.init.zeros_(self.conditioners["shared"].bias)
            # Role-specific scalar readouts; the same design in independent
            # and shared gated arms, isolating factor sharing.
            if self.use_gate:
                for role in self.directions:
                    self.gates[role] = nn.Linear(2 * d, 1)
                    nn.init.zeros_(self.gates[role].weight)
                    nn.init.zeros_(self.gates[role].bias)

    @staticmethod
    def ordered_endpoints(name, current, neighbour):
        if name == "pre":
            return neighbour, current
        if name == "next":
            return current, neighbour
        raise ValueError("Unknown edge role: " + name)

    def edge_matrix_factors(self, name):
        return self.transition["shared" if self.shared else name]

    def message(self, name, current, neighbour):
        earlier, later = self.ordered_endpoints(name, current, neighbour)
        edge = torch.cat([earlier, later], dim=-1)
        value = current if name == "next" and self.next_direction == "cur_to_next" else neighbour
        cond = current if self.condition_on == "current" else edge
        down, up = self.edge_matrix_factors(name)
        coeff = 2.0 * torch.sigmoid(self.conditioners["shared"](cond))
        gate = 2.0 * torch.sigmoid(self.gates[name](edge))
        return up(down(value) * coeff) * gate

    def encode_question(self, attrs, pid):
        # Identical role extraction, lookup, boundary/padding handling and drift
        # to AKTContextTransitionRGCN at experiment commit 3e59be1.
        current = attrs[..., self.current_start:self.current_start + 3]
        roles = [current]
        for direction in self.directions:
            start = 0 if direction == "pre" else self.current_start + 3
            roles.append(attrs[..., start:start + 3])
        role_attrs = torch.stack(roles, dim=-2)
        role_pids = torch.stack([pid, *[self.neighbour_pid(a) for a in roles[1:]]], dim=-1)
        z = self.base_encoder(role_attrs, role_pids)
        c = z[..., 0, :]
        total = torch.zeros_like(c)
        count = torch.zeros_like(c[..., :1])
        for i, name in enumerate(self.directions, 1):
            mask = self.has_neighbour(roles[i]).unsqueeze(-1)
            msg = self.message(name, c, z[..., i, :]) * mask
            total = total + msg
            count = count + mask.to(count.dtype)
        # Identical aggregation and masking to yesterday's mean variants.
        aggregate = total / count.clamp_min(1)
        c = F.relu(c + aggregate)
        c = c.masked_fill((current == 0).all(-1, keepdim=True), 0)
        if self.drift == "none":
            return c, (None, c, None, c)
        u = torch.cat([emb(current[..., i]) for i, emb in enumerate(self.field_embeddings)], -1)
        mu = self.question_scalar(pid) * (pid != 0).unsqueeze(-1)
        question = c + mu * self.question_drift_head(u)
        return question, (u, c, mu, question)


def make_model(design, view, enc, graph, args, device):
    params = dict(field_sizes=[len(m) + 3 for m in enc["fields"]],
                  n_pid=len(enc["questions"]), d_model=args.d_model,
                  d_ff=args.d_ff, n_blocks=args.n_blocks, num_attn_heads=args.num_attn_heads,
                  field_dim=args.field_dim, rgcn_hidden=args.rgcn_hidden,
                  drift=args.drift, dropout=args.dropout, l2=args.l2, seq_len=args.seq_len,
                  transition_design=design, transition_rank=args.transition_rank,
                  transition_seed=args.seed, use_question_id=False,
                  directions=("pre", "next"),
                  boundary_ids=[m["inf"] for m in enc["graph_fields"]])
    model = AKTConditionalDirection(graph=graph, **params).to(device)
    return model, params


def transition_parameters(model):
    return sum(p.numel() for module in (model.transition, model.gates, model.conditioners)
               for p in module.parameters())


def self_test(device):
    """Real backbone, pair order, sharing, neutral initialization, masking,
    matrix equivalence, causality, gradients and strict checkpoint reload."""
    a, b, c = ["a", "x", "10"], ["b", "y", "30"], ["c", "x", "50"]
    inf = ["inf"] * 3
    def event(pre, cur, nxt, target):
        attrs = [*pre, *cur, *nxt]
        return attrs, identity(attrs), target
    students = {
        "train": [event(inf, a, b, 1), event(a, b, a, 0), event(b, a, inf, 1)],
        "held": [event(inf, c, a, 0), event(c, a, inf, 1)],
    }
    vocab, qmaps = fit_pilot(students, ["train"])
    groups = {u: torch.tensor([common_group(row, vocab, qmaps) for row, _, _ in events])
              for u, events in students.items()}
    args = SimpleNamespace(d_model=16, d_ff=32, n_blocks=1, num_attn_heads=2,
                           field_dim=4, rgcn_hidden=4, seq_len=4, dropout=0.0,
                           l2=1e-5, transition_rank=4, seed=3407, drift="response")
    view = "pre_next"
    encoded, enc = encode_view(students, vocab, qmaps, groups, VIEWS[view])
    graph = graph_from_encoding(enc)
    blocks = [dict(events, loss_mask=torch.ones(len(events["response"]), dtype=torch.bool), uid=uid)
              for uid, events in encoded.items()]
    batch = collate_student_blocks(blocks)
    references = {}
    for design in DESIGNS:
        set_seed(args.seed)
        model, params = make_model(design, view, enc, graph, args, device)
        assert not model.base_encoder.use_question_id
        assert model.base_encoder.question is None
        assert torch.count_nonzero(model.question_scalar.weight) == 0
        d, k = args.d_model, args.transition_rank
        expected = (1 if model.shared else 2) * 2 * d * k
        expected += ((d if model.condition_on == "current" else 2 * d) + 1) * k
        expected += 2 * (2 * d + 1) if model.use_gate else 0
        assert transition_parameters(model) == expected
        pre = model.edge_matrix_factors("pre")
        nxt = model.edge_matrix_factors("next")
        assert (pre is nxt) == model.shared
        assert (pre[0].weight is nxt[0].weight) == model.shared
        src = torch.randn(3, d, device=device)
        dst = torch.randn(3, d, device=device)
        # Exactly same ordered pair A->B at both prediction positions.
        assert model.ordered_endpoints("pre", dst, src)[0] is src
        assert model.ordered_endpoints("next", src, dst)[0] is src
        assert model.ordered_endpoints("pre", dst, src)[1] is dst
        assert model.ordered_endpoints("next", src, dst)[1] is dst
        attrs, pid = batch["attrs"].to(device), batch["pid"].to(device)
        model.eval()
        with torch.no_grad():
            q, _ = model.encode_question(attrs, pid)
            pred, labels, _ = forward_field_batch(model, batch)
            assert torch.isfinite(q).all() and torch.isfinite(pred).all()
            assert pred.numel() == labels.numel() == 5
            assert not bool(model.has_neighbour(attrs[..., :3])[0, 0])
            assert not bool(model.has_neighbour(attrs[..., 6:9])[0, 2])
            reference = references.get(model.next_direction)
            if reference is None:
                references[model.next_direction] = q.clone(), pred.clone()
            else:
                torch.testing.assert_close(q, reference[0], rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(pred, reference[1], rtol=1e-5, atol=1e-6)
            changed = dict(batch, response=batch["response"].clone())
            changed["response"][0, 1] = 1
            after, _, _ = forward_field_batch(model, changed)
            torch.testing.assert_close(pred[:2], after[:2], rtol=1e-5, atol=1e-6)
            # Force non-neutral conditioning to exercise source/target order,
            # including the exact dense W = U diag(c) D algebra.
            if model.use_conditional:
                model.conditioners["shared"].weight.normal_(0, .1)
            if model.use_gate:
                for gate in model.gates.values():
                    gate.weight.normal_(0, .1)
            edge = torch.cat([src, dst], dim=-1)
            for role, current, neighbour in (("pre", dst, src), ("next", src, dst)):
                down, up = model.edge_matrix_factors(role)
                cond = current if model.condition_on == "current" else edge
                coeff = 2 * torch.sigmoid(model.conditioners["shared"](cond))
                dense = (up.weight.unsqueeze(0) * coeff.unsqueeze(1)) @ down.weight
                value = current if role == "next" and model.next_direction == "cur_to_next" else neighbour
                exact = (dense @ value.unsqueeze(-1)).squeeze(-1)
                if model.use_gate:
                    exact = exact * (2 * torch.sigmoid(model.gates[role](edge)))
                torch.testing.assert_close(model.message(role, current, neighbour), exact,
                                           rtol=1e-5, atol=1e-6)
        model.train()
        loss = field_batch_loss(model, batch)
        assert torch.isfinite(loss)
        loss.backward()
        for name, param in model.named_parameters():
            if name.startswith(("transition.", "gates.", "conditioners.")):
                assert param.grad is not None, name
                assert torch.isfinite(param.grad).all(), name
        restored = AKTConditionalDirection(graph=graph, **params).to(device)
        restored.load_state_dict(model.state_dict(), strict=True)
        restored.eval()
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(restored.encode_question(attrs, pid)[0],
                                       model.encode_question(attrs, pid)[0])
        print(f"PASS {design}/{view} transition_params={expected} loss={loss.item():.6f}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self_test", action="store_true")
    p.add_argument("--designs", nargs="+", choices=DESIGNS, default=list(DESIGNS))
    p.add_argument("--views", nargs="+", choices=tuple(VIEWS), default=list(VIEWS))
    p.add_argument("--transition_rank", type=int, default=16)
    p.add_argument("--data_config", type=Path, default=ROOT / "configs/data_config.json")
    p.add_argument("--dataset_name", default="yousician_context")
    p.add_argument("--output_dir", type=Path, default=None)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--subset_seed", type=int, default=1024)
    p.add_argument("--train_students", type=int, default=30)
    p.add_argument("--valid_students", type=int, default=5)
    p.add_argument("--test_students", type=int, default=5)
    p.add_argument("--num_epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--d_ff", type=int, default=512)
    p.add_argument("--n_blocks", type=int, default=4)
    p.add_argument("--num_attn_heads", type=int, default=8)
    p.add_argument("--field_dim", type=int, default=32)
    p.add_argument("--rgcn_hidden", type=int, default=32)
    p.add_argument("--drift", choices=["none", "shared", "response"], default="response")
    p.add_argument("--dropout", type=float, default=.2)
    p.add_argument("--l2", type=float, default=1e-5)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--block_size", type=int, default=128)
    p.add_argument("--cache_blocks", type=int, default=1)
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--require_cuda", action="store_true")
    args = p.parse_args()
    if args.require_cuda and not torch.cuda.is_available():
        p.error("CUDA requested but unavailable")
    if not 1 <= args.transition_rank <= args.d_model:
        p.error("transition_rank must be in [1, d_model]")
    if len(set(args.designs)) != len(args.designs) or len(set(args.views)) != len(args.views):
        p.error("Duplicate designs/views")
    if min(args.num_epochs, args.batch_size, args.log_every, args.block_size,
           args.seq_len, args.field_dim, args.rgcn_hidden, args.n_blocks,
           args.num_attn_heads, args.d_ff) < 1:
        p.error("Invalid positive size")
    if min(args.train_students, args.valid_students, args.test_students, args.cache_blocks) < 0:
        p.error("Invalid student cap/cache")
    if args.cache_blocks * args.block_size < args.seq_len:
        p.error("Replay cache must cover seq_len")
    if args.d_model % args.num_attn_heads:
        p.error("d_model must be divisible by num_attn_heads")
    return args


def atomic_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.self_test:
        self_test(device)
        return
    jobs = [(d, "pre_next") for d in args.designs]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = (args.output_dir or Path("results") /
           f"conditional_direction_train{args.train_students}_rank{args.transition_rank}_seed{args.seed}_{stamp}").resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads(args.data_config.read_text())[args.dataset_name]
    print("New run:", out, flush=True)
    students, splits, source = load_pilot(config, args.fold, args.train_students, args.valid_students,
                                         args.test_students, args.subset_seed, ROOT / "examples")
    vocab, qmaps = fit_pilot(students, splits["train"])
    groups = {u: torch.tensor([common_group(row, vocab, qmaps) for row, _, _ in events], dtype=torch.long)
              for u, events in students.items()}
    protocol = dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    students=splits, source=str(source), git=git_identity(),
                    events={k: sum(len(students[u]) for u in ids) for k, ids in splits.items()},
                    evaluation_group="common_full_nine_context",
                    model_class="compare_context_conditional_direction.AKTConditionalDirection",
                    jobs=[f"{d}_{v}_noid" for d, v in jobs],
                    early_stopping=dict(min_delta=0.001, patience=10, monitor="valid_auc"),
                    gate_activation="2*sigmoid; zero-initialized gate logits",
                    scalar_gate_input="concat(earlier RGCN, later RGCN); all arms",
                    conditioner_input="current RGCN or chronological pair RGCN",
                    edge_direction={"pre": "pre->cur", "next": "varies by design"},
                    value="neighbour except next in cur_to_next arms",
                    design_config={d: dict(condition_on=("pair" if "pair_cond" in d else "current"),
                                           next_direction=("cur_to_next" if d.endswith("cur_to_next") else "next_to_cur"),
                                           shared_matrix=d.startswith("shared_")) for d, _ in jobs},
                    aggregation="masked mean of valid incoming/outgoing edge representations",
                    shared_conditioner=True, role_specific_scalar_gate=True,
                    matched_direction_initialization=True)
    write(out / "protocol.json", protocol)
    for split, ids in splits.items():
        print(f"{split}: {len(ids)} students / {protocol['events'][split]} events", flush=True)
    print("Jobs:", ", ".join(protocol["jobs"]), flush=True)
    rows = []
    for design, view in jobs:
        name = f"{design}_{view}_noid"
        dest = out / name
        dest.mkdir()
        encoded, enc = encode_view(students, vocab, qmaps, groups, VIEWS[view])
        graph = graph_from_encoding(enc)
        train, valid, test = make_loaders(encoded, splits, args)
        set_seed(args.seed)
        model, params = make_model(design, view, enc, graph, args, device)
        train.dataset.epoch = 0
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        write(dest / "encoding.json", enc)
        write(dest / "model_params.json", params)
        def report(message):
            line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [{name}] {message}"
            print(line, flush=True)
            with (dest / "train.log").open("a") as f:
                f.write(line + "\n")
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        tn = transition_parameters(model)
        report(f"START transition_rank={args.transition_rank} transition_params={tn} total_params={n}")
        # Equal training RNG starting point across candidates, independent of
        # extra gate parameter initialization.
        set_seed(args.seed)
        start = time.monotonic()
        best_epoch, history = train_logged(model, train, valid, optimizer, args, dest, report)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.monotonic() - start
        model.load_state_dict(torch.load(dest / "qid_model.ckpt", map_location=device, weights_only=True), strict=True)
        vm, tm = evaluate_common(model, valid), evaluate_common(model, test)
        metrics = dict(model=name, design=design, view=view, transition_rank=args.transition_rank,
                       transition_parameters=tn, trainable_parameters=n, shared_matrix=model.shared, conditional=model.use_conditional, gated=model.use_gate,
                       condition_on=model.condition_on, next_direction=model.next_direction,
                       best_epoch=best_epoch, epochs_run=len(history), training_seconds=seconds,
                       stop_reason="early_stopping" if len(history)-best_epoch >= 10 else "max_epochs",
                       validation=vm, test=tm)
        write(dest / "metrics.json", metrics)
        rows.append(dict(model=name, design=design, view=view, transition_rank=args.transition_rank,
                         valid_auc=vm["overall"]["auc"], test_auc=tm["overall"]["auc"],
                         test_acc=tm["overall"]["accuracy"], test_bce=tm["overall"]["bce"],
                         common_seen_auc=tm["seen_context"]["auc"], common_seen_events=tm["seen_context"]["events"],
                         common_unseen_auc=tm["unseen_context"]["auc"], common_unseen_events=tm["unseen_context"]["events"],
                         common_novel_auc=tm["novel_combination"]["auc"], common_novel_events=tm["novel_combination"]["events"],
                         common_unknown_field_auc=tm["unknown_field"]["auc"],
                         common_unknown_field_events=tm["unknown_field"]["events"],
                         transition_parameters=tn, trainable_parameters=n, shared_matrix=model.shared, conditional=model.use_conditional, gated=model.use_gate,
                         condition_on=model.condition_on, next_direction=model.next_direction,
                         best_epoch=best_epoch, epochs_run=len(history), seconds=seconds))
        atomic_csv(out / "comparison.csv", rows)
        index = {r["design"]: r for r in rows}
        contrasts = []
        for base, candidate, factor in CONTRASTS:
            p, pn = index.get(base), index.get(candidate)
            if p and pn:
                diff = lambda a, b: None if a is None or b is None else a - b
                contrasts.append(dict(factor=factor, control=p["model"], candidate=pn["model"],
                                      control_valid_auc=p["valid_auc"], candidate_valid_auc=pn["valid_auc"],
                                      delta_valid_auc=diff(pn["valid_auc"], p["valid_auc"]),
                                      control_test_auc=p["test_auc"], candidate_test_auc=pn["test_auc"],
                                      delta_test_auc=diff(pn["test_auc"], p["test_auc"]),
                                      delta_test_bce=diff(pn["test_bce"], p["test_bce"]),
                                      delta_test_acc=diff(pn["test_acc"], p["test_acc"]),
                                      delta_common_unseen_auc=diff(pn["common_unseen_auc"], p["common_unseen_auc"]),
                                      delta_transition_params=pn["transition_parameters"]-p["transition_parameters"]))
        atomic_csv(out / "contrasts.csv", contrasts)
        report(f"DONE valid_auc={vm['overall']['auc']} test_auc={tm['overall']['auc']} seconds={seconds:.1f}")
        del model, optimizer, train, valid, test, encoded
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print("Results:", out / "comparison.csv", flush=True)


if __name__ == "__main__":
    main()
