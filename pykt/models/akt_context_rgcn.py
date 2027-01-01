"""Local question-to-question transition RGCN on the three-field base graph.

Use only known score-neighbour attributes, never their future responses. The
base typed question/skill graph is the existing TypedRGCN; the extra message
relations connect actual score neighbours to the current question.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from .akt_fmkc import AKTFMKC
from .akt_encoder_baselines import TypedRGCN


class AKTContextTransitionRGCN(AKTFMKC):
    def __init__(self, *, field_sizes, n_pid, graph, directions, rgcn_hidden=32,
                 boundary_ids, use_question_id=True, transition_rank=0, **kwargs):
        if directions not in ((), ("pre",), ("next",), ("pre", "next")):
            raise ValueError("Invalid transition directions")
        current_start = 3 if "pre" in directions else 0
        base_sizes = list(field_sizes[current_start:current_start + 3])
        expected = 3 * (1 + len(directions))
        if len(field_sizes) != expected or any(
                n != base_sizes[i % 3] for i, n in enumerate(field_sizes)):
            raise ValueError("Require 3/6/9 attributes with shared three-type vocab IDs")
        if tuple(graph.shape) != (n_pid + 1, 3) or n_pid < 1:
            raise ValueError("Expected current-three training graph")
        super().__init__(field_sizes=base_sizes, n_pid=n_pid, **kwargs)
        # Forward accepts the score context, but inherited Rasch/response
        # drift heads operate on the *current* three fields and base PID only.
        self.num_fields = expected
        self.current_start = current_start
        del self.base_head
        self.directions = directions
        self.base_encoder = TypedRGCN(base_sizes, self.response_embedding.embedding_dim,
                                      rgcn_hidden, graph, use_question_id=use_question_id)
        d = self.response_embedding.embedding_dim
        if not isinstance(transition_rank, int) or not 0 <= transition_rank <= d:
            raise ValueError("transition_rank must be an integer in [0, d_model]")
        if transition_rank and not directions:
            raise ValueError("Low-rank transitions require at least one direction")
        self.transition_rank = transition_rank
        # No intermediate activation or bias: exactly a rank <= k linear map.
        # Keep independent factors per direction and preserve the dense path.
        self.transition = nn.ModuleDict({
            key: (nn.Sequential(nn.Linear(d, transition_rank, bias=False),
                                nn.Linear(transition_rank, d, bias=False))
                  if transition_rank else nn.Linear(d, d, bias=False))
            for key in directions
        })
        if transition_rank:
            # Match the original dense layer's expected initial weight variance:
            # Var(UV) = k * (1/k) * (1/(3*d)) = 1/(3*d).
            bound = math.sqrt(3.0 / transition_rank)
            for relation in self.transition.values():
                nn.init.uniform_(relation[1].weight, -bound, bound)
        if self.drift == "none":
            self.field_embeddings.requires_grad_(False)
        self.register_buffer("boundary_ids", torch.tensor(boundary_ids, dtype=torch.long))
        # Map score neighbours' three encoded values to train-only base PIDs
        # without a dense Cartesian product or external graph library.
        self.register_buffer("radix", torch.tensor([base_sizes[1] * base_sizes[2],
                                                     base_sizes[2], 1], dtype=torch.long))
        keys, index = (graph[1:].long() * self.radix).sum(-1).sort()
        if torch.unique(keys).numel() != n_pid:
            raise ValueError("Duplicate encoded base question graph rows")
        self.register_buffer("lookup_keys", keys)
        self.register_buffer("lookup_pids", index + 1)

    def neighbour_pid(self, attrs):
        keys = (attrs.long() * self.radix).sum(-1)
        pos = torch.searchsorted(self.lookup_keys, keys.contiguous())
        safe = pos.clamp_max(self.lookup_keys.numel() - 1)
        known = (pos < self.lookup_keys.numel()) & (self.lookup_keys[safe] == keys)
        return torch.where(known, self.lookup_pids[safe], 0)

    def has_neighbour(self, attrs):
        return (attrs != 0).any(-1) & ~(attrs == self.boundary_ids).all(-1)

    def encode_question(self, attrs, pid):
        current = attrs[..., self.current_start:self.current_start + 3]
        roles = [current]
        for direction in self.directions:
            start = 0 if direction == "pre" else self.current_start + 3
            roles.append(attrs[..., start:start + 3])
        # One RGCN call for all roles: global skill messages are computed once.
        role_attrs = torch.stack(roles, dim=-2)
        role_pids = torch.stack([pid, *[self.neighbour_pid(a) for a in roles[1:]]], dim=-1)
        z = self.base_encoder(role_attrs, role_pids)
        c = z[..., 0, :]
        total = torch.zeros_like(c)
        count = torch.zeros_like(c[..., :1])
        for i, name in enumerate(self.directions, 1):
            mask = self.has_neighbour(roles[i]).unsqueeze(-1)
            total = total + self.transition[name](z[..., i, :]) * mask
            count = count + mask.to(count.dtype)
        # Direction-specific local relation aggregation; boundary nodes send
        # no message. Mean neighbours prevents doubling scale when adding next.
        c = F.relu(c + total / count.clamp_min(1))
        c = c.masked_fill((current == 0).all(-1, keepdim=True), 0)
        if self.drift == "none":
            return c, (None, c, None, c)
        u = torch.cat([emb(current[..., i]) for i, emb in enumerate(self.field_embeddings)], -1)
        mu = self.question_scalar(pid) * (pid != 0).unsqueeze(-1)
        question = c + mu * self.question_drift_head(u)
        return question, (u, c, mu, question)
