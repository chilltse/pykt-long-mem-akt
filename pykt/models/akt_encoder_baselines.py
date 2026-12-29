"""Encoder-only AKT baselines for student_fields_v1 (no graph-library dependency)."""
import torch
from torch import nn
from torch.nn import functional as F
from .akt_fmkc import AKTFMKC


def training_graph(loader, n_pid, n_fields):
    """One typed edge per (training question, field value). No responses/holdout."""
    table = torch.zeros(n_pid + 1, n_fields, dtype=torch.long)
    seen = torch.zeros(n_pid + 1, dtype=torch.bool)
    for uid in loader.dataset.ids:
        student = loader.dataset.students[uid]
        rows = torch.unique(torch.cat((student["pid"][:, None], student["attrs"]), 1), dim=0)
        for row in rows:
            pid = int(row[0])
            if pid <= 0:
                raise ValueError("Training question must be in train vocabulary")
            if seen[pid] and not torch.equal(table[pid], row[1:]):
                raise ValueError(f"Conflicting field vectors for training KC {pid}")
            table[pid] = row[1:]
            seen[pid] = True
    if not seen[1:].all():
        raise ValueError("Graph does not cover training question vocabulary")
    return table


class FieldSum(nn.Module):
    """Independent full-width lookup table per field; no factorization."""
    def __init__(self, field_sizes, d_model):
        super().__init__()
        self.tables = nn.ModuleList(nn.Embedding(n, d_model, padding_idx=0) for n in field_sizes)
        for emb in self.tables:
            nn.init.normal_(emb.weight, std=0.5 / len(field_sizes)**0.5)
            with torch.no_grad():
                emb.weight[0].zero_()

    def forward(self, attrs, pid):
        return sum(emb(attrs[..., i]) for i, emb in enumerate(self.tables))


class TypedRGCN(nn.Module):
    """Two-layer bidirectional question <-> field-value graph, MPKT-inspired.

    Train KC nodes have learned initial IDs. An unseen KC has a zero ID
    embedding and receives messages from its own known field values only.
    With use_question_id=False, train and unseen query nodes instead begin
    from shared field embeddings. Held-out combinations never contribute edges
    to training skill nodes.
    """
    def __init__(self, field_sizes, d_model, hidden, graph, *, use_question_id=True):
        super().__init__()
        self.register_buffer("graph", graph.long())
        self.use_question_id = use_question_id
        self.skills = nn.ModuleList(nn.Embedding(n, hidden, padding_idx=0) for n in field_sizes)
        if use_question_id:
            self.question = nn.Embedding(graph.shape[0], hidden, padding_idx=0)
        else:
            self.question = None
            # No free parameter per question: initialize from the same skill
            # values for both training nodes and unseen query combinations.
            self.q_init = nn.Linear(len(field_sizes) * hidden, hidden, bias=False)
        self.s_self = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in field_sizes)
        self.q_to_s = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in field_sizes)
        self.s_to_q1 = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in field_sizes)
        self.s_to_q2 = nn.ModuleList(nn.Linear(hidden, d_model, bias=False) for _ in field_sizes)
        self.q_self1 = nn.Linear(hidden, hidden, bias=False)
        self.q_self2 = nn.Linear(hidden, d_model, bias=False)
        # graph[0] is reserved, and has no edges.
        for i, n in enumerate(field_sizes):
            degree = torch.bincount(graph[1:, i], minlength=n).clamp_min(1)
            self.register_buffer(f"degree_{i}", degree, persistent=False)

    def field_init(self, attrs):
        return self.q_init(torch.cat([skill(attrs[..., i])
                                     for i, skill in enumerate(self.skills)], dim=-1))

    def forward(self, attrs, pid):
        if self.use_question_id:
            q0 = self.question.weight[1:]
            query_q0 = self.question(pid)
        else:
            q0 = self.field_init(self.graph[1:])
            query_q0 = self.field_init(attrs)
        q1 = self.q_self1(query_q0)
        s1_messages = []
        for i, skill in enumerate(self.skills):
            s0 = skill.weight
            # Relation-specific, degree-normalized messages from every train KC.
            aggregate = s0.new_zeros(s0.shape).index_add(
                0, self.graph[1:, i], self.q_to_s[i](q0))
            aggregate = aggregate / getattr(self, f"degree_{i}").unsqueeze(-1)
            s1 = F.relu(self.s_self[i](s0) + aggregate)
            q1 = q1 + F.embedding(attrs[..., i], self.s_to_q1[i](s0))
            s1_messages.append(F.embedding(attrs[..., i], self.s_to_q2[i](s1)))
        result = F.relu(self.q_self2(F.relu(q1)) + sum(s1_messages))
        return result.masked_fill((attrs == 0).all(dim=-1, keepdim=True), 0)


class AKTEncoderBaseline(AKTFMKC):
    """Replace only FMKC base question representation. AKT and drift unchanged."""
    def __init__(self, *, variant, graph=None, rgcn_hidden=32, nonlinear_hidden=None, **kwargs):
        if kwargs.pop("encoder_backend", "legacy") != "legacy":
            raise ValueError("Baseline comparison requires legacy encoder path")
        # Both branches default to legacy FMKC. The experiment branch does
        # not accept encoder_backend, so never forward it to the superclass.
        super().__init__(**kwargs)
        d = self.response_embedding.embedding_dim
        sizes = [e.num_embeddings for e in self.field_embeddings]
        self.variant = variant
        if variant == "nonlinear":
            h = d if nonlinear_hidden is None else nonlinear_hidden
            self.base_encoder = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, d))
        else:
            del self.base_head
        if variant == "sum":
            self.base_encoder = FieldSum(sizes, d)
        elif variant in ("rgcn", "rgcn_noid"):
            if graph is None:
                raise ValueError("RGCN requires the training-only graph")
            self.base_encoder = TypedRGCN(sizes, d, rgcn_hidden, graph,
                                          use_question_id=variant == "rgcn")
        elif variant != "nonlinear":
            raise ValueError(variant)
        # In no-drift runs the inherited embeddings are needed only for the
        # input range checks, not representation learning.
        if self.drift == "none" and variant != "nonlinear":
            self.field_embeddings.requires_grad_(False)

    def encode_question(self, attrs, pid):
        # The efficiency branch exposes _validate_question; the experiment
        # branch performs these checks inline in AKTFMKC.encode_question.
        validate = getattr(self, "_validate_question", None)
        if validate is not None:
            validate(attrs, pid)
        else:
            if attrs.dtype not in (torch.int32, torch.int64) or pid.dtype not in (torch.int32, torch.int64):
                raise ValueError("Field IDs and pid must be integers")
            if attrs.shape[-1] != self.num_fields or pid.shape != attrs.shape[:-1]:
                raise ValueError("Field and pid shapes do not match")
            for i, emb in enumerate(self.field_embeddings):
                if ((attrs[..., i] < 0) | (attrs[..., i] >= emb.num_embeddings)).any():
                    raise ValueError("Field ID out of range")
            if ((pid < 0) | (pid > self.n_pid)).any():
                raise ValueError("pid out of range")
        u = None
        if self.variant == "nonlinear":
            u = torch.cat([e(attrs[..., i]) for i, e in enumerate(self.field_embeddings)], -1)
            z = self.base_head(u)
            c = z + self.base_encoder(z)
        else:
            c = self.base_encoder(attrs, pid)
        if self.drift == "none":
            return c, (None, c, None, c)
        if u is None:
            u = torch.cat([e(attrs[..., i]) for i, e in enumerate(self.field_embeddings)], -1)
        mu = self.question_scalar(pid) * (pid != 0).unsqueeze(-1)
        question = c + mu * self.question_drift_head(u)
        return question, (u, c, mu, question)

