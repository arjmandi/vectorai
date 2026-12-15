"""Permutation-equivariant corrections and full-list training losses."""

import numpy as np
import torch
from torch import nn

from .patience import field
from .race_jet import moments
from .reading_budget import log_wait


class Correction(nn.Module):
    def __init__(self, width, pooled=True):
        super().__init__()
        self.pooled = pooled
        self.local = nn.Sequential(
            nn.Linear(width, 64), nn.SiLU(), nn.Dropout(0.12), nn.Linear(64, 24), nn.SiLU()
        )
        self.mix = nn.Sequential(nn.Linear(72, 40), nn.SiLU(), nn.Dropout(0.10), nn.Linear(40, 1))
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self, features, prior):
        h = self.local(features)
        if self.pooled:
            top = (h * prior.softmax(1).unsqueeze(-1)).sum(1, keepdim=True)
            mu = h.mean(1, keepdim=True)
            x = torch.cat([h, top.expand_as(h), h - mu], dim=2)
        else:
            x = torch.cat([h, h, h], dim=2)
        return 2.5 * torch.tanh(self.mix(x).squeeze(-1) * 0.4)


def append(logit, word):
    a = logit.astype("d")
    shift = log_wait(word, 1024.0)
    by_word = a - shift
    blocks = [a, shift]
    for x in (a, by_word):
        v = x - x.max(1, keepdims=True)
        s = np.exp(v)
        other = s.sum(1, keepdims=True) - s
        blocks.extend((v, s, np.log(1.0e-8 + other), s / (other + s), x - x.mean(1, keepdims=True)))
    return np.stack(blocks, axis=2).astype("f")


def partition(z, cost, required, budget, kind, tol=3e-4):
    """Provide derivatives at the exact current logits. No higher-order gradients."""
    u = z.detach().double().numpy()
    if kind in ("ordered", "combined"):
        # A blocking probability numerically equal to one, so only D(P,sum r_i) is needed.
        r = moments(u, cost, required, 1e-4, tol, 0)
    else:
        s = u - log_wait(cost, 1024.0)
        w = np.full_like(cost, 150) if kind == "same" else cost
        if kind == "mean":
            r = moments(s, w, required, budget, tol, 0)
        elif kind in ("integral", "joint", "same"):
            r = field(s, w, required, budget, tol)
        else:
            raise ValueError("Invalid training objective")
    # Forward value and supplied derivative use the same normalized event.
    value = torch.from_numpy(-np.log(r.probability)).to(z)
    grad = torch.from_numpy(-r.gradient).to(z)
    if not torch.isfinite(value).all() or not torch.isfinite(grad).all():
        raise FloatingPointError("Invalid loss")
    return value + ((z - z.detach()) * grad).sum(1)


def objective(z, word, arrangement, count, budget, kind, tol=3.0e-4):
    p = arrangement
    k = int(count)
    s = z.gather(1, p)
    neg = torch.logsumexp(s[:, k:], 1, keepdim=True)
    solo = torch.nn.functional.softplus(neg - s[:, :k]).mean(1)
    if kind in ("solo", "local"):
        return solo
    w = np.take_along_axis(word, arrangement.numpy(), axis=1)
    joint = partition(s, w, k, budget, kind, tol)
    if kind in ("ordered", "integral"):
        return joint
    return joint + 0.5 * solo
