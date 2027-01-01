"""Static, bounded monotone residual NeuralCDM for held-out-user calibration.

V2 is an architectural variant, not checkpoint-compatible with V1.
"""
import torch
from torch import nn
from torch.nn import functional as F


class PositiveLinear(nn.Linear):
    """Positive row-normalized weights: fixed L1 gain, independent of width."""
    def forward(self, x):
        w = F.softplus(self.weight)
        w = 2.0 * w / w.sum(dim=1, keepdim=True).clamp(min=1e-12)
        return F.linear(x, w, self.bias)


class NeuralCDM(nn.Module):
    VERSION = "bounded_monotone_residual_v2"

    def __init__(self, num_users, num_items, skills=9, hidden=(512,256)):
        super().__init__()
        # Reject legacy V1 state_dict on strict load; same weight shapes do
        # not imply the same forward model.
        self.register_buffer("architecture_version", torch.tensor(2, dtype=torch.long))
        self.student = nn.Embedding(num_users, skills)
        self.difficulty = nn.Embedding(num_items+1, skills, padding_idx=0)
        self.discrimination = nn.Embedding(num_items+1, 1, padding_idx=0)
        self.net = nn.Sequential(PositiveLinear(skills, hidden[0]), nn.Tanh(),
                                 PositiveLinear(hidden[0], hidden[1]), nn.Tanh(),
                                 PositiveLinear(hidden[1], 1))
        with torch.no_grad():
            # Embedding scale must not shrink with catalogue/user count.
            self.student.weight.normal_(0., .15)
            self.difficulty.weight.normal_(0., .15)
            self.discrimination.weight.fill_(1.)
            for layer in self.net:
                if isinstance(layer, nn.Linear):
                    layer.weight.normal_(0., .5)
                    layer.bias.zero_()
            self.difficulty.weight[0].zero_()
            self.discrimination.weight[0].zero_()

    @torch.no_grad()
    def set_base_rate(self, rate):
        # The *training* prevalence is an intercept, not a prediction target.
        if not 0. < rate < 1.:
            raise ValueError("Base rate must be strictly between zero and one")
        import math
        self.net[-1].bias.fill_(math.log(rate / (1. - rate)))

    def item_parameters(self, item, cold=None):
        d, a = self.difficulty(item), self.discrimination(item)
        if cold is not None:
            cd, ca = cold
            mask = (item == 0).unsqueeze(-1)
            d = torch.where(mask, cd, d)
            a = torch.where(mask, ca, a)
        return d.sigmoid(), a.sigmoid()

    def logits(self, student_logits, item, q, cold=None):
        difficulty, discrimination = self.item_parameters(item, cold)
        x = discrimination * q * (student_logits.sigmoid()-difficulty)
        # Strict positive slope in every active coordinate, even when the
        # nonlinear branch saturates. Averaging avoids an automatic logit
        # multiplier for items with many active skills. Q=0 -> intercept.
        direct = 8.0 * x.sum(dim=-1) / q.sum(dim=-1).clamp(min=1.)
        return direct + self.net(x).squeeze(-1)

    def forward(self, user, item, q):
        return self.logits(self.student(user), item, q)

    @torch.no_grad()
    def priors(self, training_q):
        q = training_q[1:]
        sum_q = q.sum(dim=0)
        d = (self.difficulty.weight[1:]*q).sum(dim=0)/sum_q.clamp(min=1)
        a = self.discrimination.weight[1:].mean(dim=0)
        return self.student.weight.mean(dim=0).detach(), (d.detach(), a.detach())
