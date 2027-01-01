"""Static original-style NeuralCDM with explicit held-out-user calibration API."""
import torch
from torch import nn
from torch.nn import functional as F


class PositiveLinear(nn.Linear):
    def forward(self, x):
        return F.linear(x, self.weight.abs(), self.bias)


class NeuralCDM(nn.Module):
    def __init__(self, num_users, num_items, skills=9, hidden=(512,256)):
        super().__init__()
        self.student = nn.Embedding(num_users, skills)
        self.difficulty = nn.Embedding(num_items+1, skills, padding_idx=0)
        self.discrimination = nn.Embedding(num_items+1, 1, padding_idx=0)
        self.net = nn.Sequential(PositiveLinear(skills, hidden[0]), nn.Sigmoid(),
                                 PositiveLinear(hidden[0], hidden[1]), nn.Sigmoid(),
                                 PositiveLinear(hidden[1], 1))
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Embedding)):
                nn.init.xavier_normal_(layer.weight)
                if isinstance(layer, nn.Linear):
                    nn.init.zeros_(layer.bias)
        with torch.no_grad():
            # Positive weights have a large positive row sum at Xavier scale.
            # Center the sigmoid inputs around zero at the neutral h=0.5
            # state, preserving the original positive-weight architecture.
            # Otherwise a wide second layer starts deep in saturation.
            for layer in (self.net[2], self.net[4]):
                layer.bias.copy_(-0.5 * layer.weight.abs().sum(dim=1))
            self.difficulty.weight[0].zero_()
            self.discrimination.weight[0].zero_()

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
        return self.net(x).squeeze(-1)

    def forward(self, user, item, q):
        return self.logits(self.student(user), item, q)

    @torch.no_grad()
    def priors(self, training_q):
        # Average only active trained components for cold items and for
        # students with support missing that skill. Unobserved skill -> logit 0.
        q = training_q[1:]
        sum_q = q.sum(dim=0)
        d = (self.difficulty.weight[1:]*q).sum(dim=0)/sum_q.clamp(min=1)
        a = self.discrimination.weight[1:].mean(dim=0)
        return self.student.weight.mean(dim=0).detach(), (d.detach(), a.detach())
