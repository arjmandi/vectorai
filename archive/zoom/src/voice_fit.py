"""Attention over the units of a chapter to predict a direction for an unseen account."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .portrait import ensure
from .voice_encoder import normalize

SCALE = 48.0
KL = 0.03
ANGLE = 2.0
SEED = 31415
EPOCHS = 16
STEP = 0.0012
CLIP = 3.0
WIDTH = 48


def geometry(vectors, ptr, cost):
    u = np.asarray(vectors, float)
    c = np.asarray(cost, float)
    p = np.asarray(ptr)
    ensure(
        len(p) >= 3
        and p[0] == 0
        and p[-1] == len(c) == len(u)
        and (np.diff(p) > 0).all()
        and (c > 0).all()
        and (abs(np.linalg.norm(u, axis=1) - 1) < 1e-4).all()
    )
    book = np.repeat(np.arange(len(p) - 1), np.diff(p))
    raw = u * c[:, None]
    centers = np.add.reduceat(raw, p[:-1], axis=0)
    z = normalize(centers)
    every = u @ z.T
    i = np.arange(len(u))
    own = every[i, book].copy()
    every[i, book] = -np.inf
    rival = every.max(1)
    every[i, book] = 0
    other = every.sum(1) / (len(z) - 1)
    outside = centers[book] - raw
    other_norm = np.linalg.norm(outside, axis=1)
    # A single unit has no independent support inside its chapter.
    without = np.where(
        np.diff(p)[book] == 1, 0.0, np.einsum("ij,ij->i", outside, u) / np.maximum(other_norm, 1e-8)
    )
    global_score = u @ normalize(centers.sum(0, keepdims=True))[0]
    adjacent = np.einsum("ij,ij->i", u[1:], u[:-1])
    adjacent[book[:-1] != book[1:]] = 0
    left = np.r_[0, adjacent]
    right = np.r_[adjacent, 0]
    mass = np.add.reduceat(c, p[:-1])
    x = np.column_stack(
        [
            np.log1p(c),
            c / mass[book],
            global_score,
            own,
            without,
            other,
            rival,
            own - rival,
            without - rival,
            without - other,
            own - global_score,
            left,
            right,
            (left + right) / 2,
            np.maximum(left, right),
            np.minimum(left, right),
        ]
    )
    ensure(np.isfinite(x).all())
    return x


def augment(u, p, src, forecasts):
    x = np.column_stack(
        [src.x, src.prior, forecasts["match"], forecasts["effect"], geometry(u, p, src.cost)]
    )
    ensure(len(x) == len(u) and x.shape[1] == 219 and np.isfinite(x).all())
    return x.astype("f")


def owner(ptr):
    ensure(ptr.ndim == 1 and ptr[0] == 0 and (np.diff(ptr) > 0).all())
    return torch.from_numpy(np.repeat(np.arange(len(ptr) - 1, dtype="i8"), np.diff(ptr)))


def probabilities(cost, ids, n, logits):
    ensure(cost.ndim == ids.ndim == logits.ndim == 1 and len(cost) == len(ids) == len(logits))
    prior = cost / cost.new_zeros(n).index_add(0, ids, cost)[ids]
    a = prior * logits.exp()
    mass = a.new_zeros(n).index_add(0, ids, a)
    return prior, a / mass[ids]


def pool(emb, weights, ids, n):
    display = emb.new_zeros((n, emb.size(1))).index_add(0, ids, emb * weights[:, None])
    return F.normalize(display, dim=1)


def objective(emb, cost, ids, refs, chapters, n, logits):
    pi, w = probabilities(cost, ids, n, logits)
    q = pool(emb, w, ids, n)
    scores = refs @ q.T
    weight = 1 / torch.bincount(chapters, minlength=n).to(cost.dtype)[chapters] / n
    correct = scores[torch.arange(len(scores)), chapters]
    ce = weight @ F.cross_entropy(scores * SCALE, chapters, reduction="none")
    cos = weight @ correct
    kl = (w * (w.log() - pi.log())).sum() / n
    total = ce + ANGLE * (1 - cos) + KL * kl
    tops = (scores == correct[:, None]).sum(1)
    hit = weight @ ((correct == scores.amax(1)).to(cost.dtype) / tops)
    return total, torch.stack([total, ce, cos, kl, hit]).detach()


class Attention(nn.Module):
    def __init__(self, width=219):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        raw = self.net(x).flatten()
        return CLIP * torch.tanh(raw / CLIP)
