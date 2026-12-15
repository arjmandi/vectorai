"""Learned perturbations from fixed word vectors and losses on exposed faces."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .vertex_atlas import V
from .vertex_data import D, N

LOSSES = ("vector", "values", "faces")


class Step(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.mid = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 2), nn.GELU(), nn.Linear(2 * width, width)
        )

    def forward(self, x, vis):
        b, n, d = x.shape
        u = self.qkv(self.norm(x)).view(b, n, 3, self.heads, d // self.heads)
        q, k, v = u.permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=vis[:, None, None, :])
        x = x + self.out(y.transpose(1, 2).reshape(b, n, d))
        return x + self.mid(x)


class Flow(nn.Module):
    def __init__(self, document, width=D, heads=4, steps=2):
        super().__init__()
        if width <= 0 or heads <= 0 or width % heads or steps < 0:
            raise ValueError("Check architecture")
        self.document = document
        self.width = width
        self.embed = nn.Linear(2 * D, width)
        self.position = nn.Parameter(torch.randn(1, 300 if document else N, width) * 0.07)
        self.steps = nn.ModuleList([Step(width, heads) for _ in range(steps)])
        self.read = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, D))
        self.size = steps

    def forward(self, features, vis):
        base = features[..., D:] if self.document else features[..., :D]
        y = self.embed(features * math.sqrt(D)) + self.position[:, : features.shape[1]]
        for layer in self.steps:
            y = layer(y, vis)
        return F.normalize(base + self.read(y) * (0.5 / math.sqrt(D)), dim=-1)


def join(pair):
    q, d = pair
    if q.shape != (V, D) or d.shape != q.shape:
        raise ValueError("Wrong lookup shapes")
    return torch.cat([torch.as_tensor(z, dtype=torch.float32) for z in pair], dim=-1)


def per_position(left, right):
    return ((left - right) ** 2).sum(-1)


def faces(prediction, truth, keep, probes, available, document):
    """Mean-square value error, Bregman divergence, and active-edge change.

    A batch shares a set of unrelated probes. For the query branch each probe
    set is one document. For the document branch the probe rows are questions.
    """
    if not document:
        x = prediction @ probes.flatten(0, 1).T
        y = truth @ probes.flatten(0, 1).T
        x = x.reshape(*x.shape[:-1], *probes.shape[:2]).masked_fill(~available, -10.0)
        y = y.reshape_as(x).masked_fill(~available, -10.0)
    else:
        x = probes.flatten(0, 1) @ prediction.transpose(1, 2)
        y = probes.flatten(0, 1) @ truth.transpose(1, 2)
        x = x.masked_fill(~keep[:, None, :], -10.0)
        y = y.masked_fill(~keep[:, None, :], -10.0)
    full, idx = y.max(dim=-1)
    estimate, other = x.max(dim=-1)
    exposed = x.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    gap = estimate - exposed
    square = (estimate - full) ** 2
    swap = (idx != other).float()
    if document:
        # score differences on each whole question as well as each direction
        err = (estimate - full).reshape(len(keep), len(probes), -1)
        whole = (err.mean(-1) ** 2).mean()
    else:
        whole = ((estimate - full).mean(1) ** 2).mean()
    return square.mean(), whole, gap.mean(), swap.mean()


def loss(mode, prediction, truth, keep, probes, available, document):
    error = per_position(prediction, truth)
    mse = error.mean() if not document else (error * keep).sum() / keep.sum()
    if mode == "vector":
        return mse, torch.stack(
            (
                mse.detach(),
                mse.new_zeros(()),
                mse.new_zeros(()),
                mse.new_zeros(()),
                mse.new_zeros(()),
            )
        )
    if mode not in LOSSES:
        raise ValueError("Unknown training rule")
    value, whole, gap, swap = faces(prediction, truth, keep, probes, available, document)
    combined = mse + 18 * value + 100 * whole
    if mode == "faces":
        combined = combined + 3 * gap
    return combined, torch.stack((mse, value, whole, gap, swap)).detach()
