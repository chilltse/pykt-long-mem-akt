"""Chunked DeepIRT and Q-constrained, item-independent ability variants.

DeepIRT uses the original scalar layers and memory equations. The two vector
variants share exactly the same memory and skill-read parameterization.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .deep_irt import DeepIRT

MODELS = ("DeepIRT", "Q-DeepIRT", "NCD-DeepIRT")
SKILL_DIM = 9


class BoundedPositiveLinear(nn.Linear):
    def forward(self, x):
        w = F.softplus(self.weight)
        return F.linear(x, 2. * w / w.sum(-1, keepdim=True).clamp(min=1e-12), self.bias)


class SkillDeepIRT(DeepIRT):
    def __init__(self, num_items, model="DeepIRT", dim_s=32, size_m=50,
                 dropout=.2, ncd_hidden=(64,32), rasch_scale=8.):
        if model not in MODELS or num_items < 1:
            raise ValueError("Unknown model or empty training vocabulary")
        # ID 0 is reserved for padding/cold items and is never learned as an item.
        super().__init__(num_items+1, dim_s, size_m, dropout=dropout)
        self.variant = model
        self.model_name = model
        self.rasch_scale = float(rasch_scale)
        # Unused in the original forward path (not counted as trainable here).
        del self.p_layer
        self.vector = model != "DeepIRT"
        if self.vector:
            del self.f_layer, self.ability_layer, self.diff_layer
            # Fixed, learned addressing over memory slots, independent of item.
            self.skill_read_logits = nn.Parameter(torch.empty(SKILL_DIM,size_m))
            self.ability_weight = nn.Parameter(torch.empty(SKILL_DIM,dim_s))
            self.ability_bias = nn.Parameter(torch.zeros(SKILL_DIM))
            nn.init.normal_(self.skill_read_logits, std=.3)
            nn.init.xavier_uniform_(self.ability_weight)
            self.diff_layer = nn.Linear(dim_s,SKILL_DIM)
            nn.init.normal_(self.diff_layer.weight,std=.05)
            nn.init.zeros_(self.diff_layer.bias)
            self.match_bias = nn.Parameter(torch.zeros(()))
            if model == "NCD-DeepIRT":
                h1,h2=ncd_hidden
                self.ncd = nn.Sequential(BoundedPositiveLinear(SKILL_DIM,h1), nn.Tanh(),
                                         BoundedPositiveLinear(h1,h2), nn.Tanh(),
                                         BoundedPositiveLinear(h2,1,bias=False))
                for layer in self.ncd:
                    if isinstance(layer, nn.Linear):
                        nn.init.normal_(layer.weight,std=.5)
                        if layer.bias is not None: nn.init.zeros_(layer.bias)

    @torch.no_grad()
    def set_base_rate(self, rate):
        if not 0.<rate<1.:
            raise ValueError("Expected both training classes")
        # Identical initialization for Q and NCD; leave original DeepIRT unchanged.
        if self.vector:
            self.match_bias.fill_(math.log(rate/(1.-rate)))

    def initial_state(self, batch_size):
        return self.Mv0.unsqueeze(0).expand(batch_size,-1,-1)

    def _cold_embeddings(self, ids, r):
        k = self.k_emb_layer(ids)
        v = self.v_emb_layer(ids + self.num_c*r)
        if not self.training:
            cold = ids.eq(0).unsqueeze(-1)
            k = torch.where(cold,self.k_emb_layer.weight[1:].mean(0),k)
            neg = self.v_emb_layer.weight[1:self.num_c].mean(0)
            pos = self.v_emb_layer.weight[self.num_c+1:].mean(0)
            v = torch.where(cold,torch.where(r.unsqueeze(-1).bool(),pos,neg),v)
        return k,v

    def profile(self, memory):
        """Item-independent ability before the next response, [..., slots, dim]."""
        if not self.vector:
            raise ValueError("Original DeepIRT has a question-conditioned ability")
        a = self.skill_read_logits.softmax(-1)
        h = torch.einsum("ks,...sd->...kd",a,memory)
        # No current question, embedding or Q enters this read.
        return ((h*self.ability_weight).sum(-1)+self.ability_bias).sigmoid()

    def item_difficulty(self, ids):
        k = self.k_emb_layer(ids)
        if not self.training:
            k=torch.where(ids.eq(0).unsqueeze(-1),self.k_emb_layer.weight[1:].mean(0),k)
        d=self.diff_layer(k)
        return d.sigmoid() if self.vector else d

    def match(self, theta, difficulty, q):
        """Both vector variants use same fixed-discrimination masked Rasch path."""
        x = q * (theta - difficulty)
        z = self.match_bias + self.rasch_scale*x.sum(-1)/q.sum(-1).clamp(min=1.)
        if self.variant == "NCD-DeepIRT":
            z = z + self.ncd(x).squeeze(-1)
        return z

    def forward_chunk(self, ids, r, q, valid, state=None, details=False):
        """Predict t from M[t-1], then write r[t]. Padding never updates state.

        Returns logits [B,T], state after chunk, and optional ability/difficulty
        [B,T,1 or 9]. Caller controls TBPTT detachment, not this model.
        """
        if state is None:
            state = self.initial_state(ids.shape[0])
        k,v = self._cold_embeddings(ids,r)
        w = torch.softmax(torch.matmul(k,self.Mk.T),dim=-1)
        erase = torch.sigmoid(self.e_layer(v))
        add = torch.tanh(self.a_layer(v))
        prior=[]
        for t in range(ids.shape[1]):
            prior.append(state)
            wt=w[:,t].unsqueeze(-1)
            updated=state*(1-wt*erase[:,t].unsqueeze(1))+wt*add[:,t].unsqueeze(1)
            state=torch.where(valid[:,t,None,None],updated,state)
        before=torch.stack(prior,dim=1)
        if self.vector:
            theta=self.profile(before)
            difficulty=self.diff_layer(self.dropout_layer(k)).sigmoid()
            z=self.match(theta,difficulty,q)
        else:
            f=torch.tanh(self.f_layer(torch.cat([(w.unsqueeze(-1)*before).sum(-2),k],dim=-1)))
            theta=self.ability_layer(self.dropout_layer(f))
            difficulty=self.diff_layer(self.dropout_layer(k))
            z=(3.*theta-difficulty).squeeze(-1)
        return z,state,(theta,difficulty) if details else None
