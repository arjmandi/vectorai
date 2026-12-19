"""Causal scores for continuing. Arithmetic at query time is separable by row."""

import torch
from torch import nn
from torch.nn import functional as F

MODES = ("next", "need", "clairvoyant", "min_log", "min_square", "hazard_log", "hazard_square")


class Forecast(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        if kind not in MODES:
            raise ValueError("Check estimator")
        self.kind = kind
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("spread", torch.ones(width))
        self.score = nn.Sequential(
            nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)
        )

    @torch.no_grad()
    def normalize(self, x):
        self.center.copy_(x.mean((0, 1)))
        self.spread.copy_(torch.clamp(x.std((0, 1)), min=0.01))

    def local(self, x):
        return self.score(torch.clamp((x - self.center) / self.spread, -6, 6)).squeeze(-1)

    def forward(self, x):
        f = self.local(x)
        if self.kind.startswith("hazard"):
            a = f[:, :1]
            return torch.cat([a, a - torch.cumsum(F.softplus(f[:, 1:]), dim=1)], dim=1)
        if self.kind.startswith("min"):
            return f.cummin(1).values
        return f

    def loss(self, x, y):
        v = self(x)
        if self.kind.endswith("square"):
            return F.mse_loss(torch.sigmoid(v), y)
        return F.binary_cross_entropy_with_logits(v, y)

    def one(self, x, last=None):
        value = self.local(x)
        if last is None:
            return value
        if self.kind.startswith("hazard"):
            return last - F.softplus(value)
        return torch.minimum(last, value)
