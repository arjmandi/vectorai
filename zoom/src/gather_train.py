"""Train two small token projections on frozen encoder outputs, without answer words."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .beacon import require

DIM = 64
MULT = 7.0


class Projector(nn.Module):
    def __init__(self):
        super().__init__()
        self.question = nn.Linear(384, DIM)
        self.document = nn.Linear(384, DIM)
        self.document.load_state_dict(self.question.state_dict())
        self.gate = nn.Linear(384, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def project(self, x, query):
        y = F.layer_norm(x, (384,))
        z = F.dropout(y, 0.08, self.training)
        a = self.question(z) if query else self.document(z)
        a = F.normalize(a, dim=-1, eps=1e-8)
        return (a, 2 * torch.sigmoid(self.gate(z).squeeze(-1))) if query else a

    def forward(self, q, qok, d, dok):
        u, w = self.project(q, True)
        v = self.project(d, False)
        return match(u, w * qok, v, dok)


def match(u, weights, v, ok):
    """The document batch has a fixed number of candidates for each query."""
    n = len(u)
    g = len(v) // n
    value = torch.bmm(u, v.reshape(n, -1, DIM).transpose(1, 2))
    value = value.masked_fill(~ok.reshape(n, 1, -1), -2.0)
    maxima = value.reshape(n, u.shape[1], g, v.shape[1]).amax(-1)
    return (weights[:, :, None] * maxima).sum(1) * MULT


def rotate(addresses, truth, rng):
    a = addresses
    n = len(a)
    require(
        a.shape == (n, 8)
        and truth.shape == (n,)
        and np.all(np.diff(np.sort(a, axis=1), axis=1) > 0),
        "Non-distinct source suggestions",
    )
    rows = np.arange(n)
    first = a[rows, (truth == a[:, 0]).astype(int)]
    ok = (a != truth[:, None]) & (a != first[:, None])
    sample = np.argmax(np.where(ok, rng.uniform(size=a.shape), -1.0), axis=1)
    third = a[rows, sample]
    require(np.all((first != third) & (third != truth) & (truth != first)), "Bad training draw")
    return np.column_stack((truth, first, third))


def partition(sizes, rng, batch):
    order = np.argsort(sizes, kind="stable")
    batches = list(np.array_split(order, math.ceil(len(order) / batch)))
    rng.shuffle(batches)
    return batches


def indices(p, rows):
    size = p[rows + 1] - p[rows]
    k = np.arange(size.max())
    use = k < size[:, None]
    return (torch.from_numpy(p[rows, None] + np.where(use, k, 0)), torch.from_numpy(use))
