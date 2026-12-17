"""Enclose the answer endpoints without looking at the direct equilibrium."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .feather_torch import calculation
from .junction import error_bound, gather, gradients, send

DENSITIES = (1, 2, 4, 8, 16, 32)
LIPSCHITZ = 1.13
ALLOWANCE = 1e-10


@dataclass
class Iteration:
    args: tuple
    mass: torch.Tensor
    denom: torch.Tensor
    load: torch.Tensor
    word: torch.Tensor

    @classmethod
    def make(cls, args):
        m, c, u, n, v, h = args
        return cls(
            args, m + h.sum(-1), n + h.sum(1).transpose(1, 2), m[..., None] * u, n[..., None] * v
        )

    def advance(self, z):
        _, c, _, _, _, h = self.args
        s = (self.word + gather(h, z)) / self.denom[..., None]
        return calculation(self.mass, c, self.load + send(h, s), False), s

    def barrier(self):
        _, c, _, n, _, h = self.args
        # The response to unit local anchors and a clamped zero question.
        b = calculation(self.mass, c, self.args[0][..., None], False)
        extra = gather(h, b)
        return b, extra, n[..., None] + extra

    def radii(self, z, s, aux):
        m, _, _, n, _, _ = self.args
        gz, gs = gradients(*self.args, z, s)
        first = error_bound(m, n, gz, gs).unsqueeze(1)
        b, extra, denom = aux
        a = (gz.abs() / m[..., None]).amax(1, keepdim=True)
        r = ((gs.abs() + extra * a) / denom).amax(1, keepdim=True)
        second = b * a + (1 - b) * r
        return first.expand_as(z), second


def logits(model, h, x, z, valid):
    tail = model.refine.after(h, x, z, valid)
    raw = model.output(tail)[..., :2]
    return raw.masked_fill(~valid[:, :, None], -1.0e4)


def propagate(model, x, error, valid):
    """Fixed local features. Only the transported value and its product can change."""
    layer = model.refine
    _, b, c = layer.mix.weight.chunk(3, dim=1)
    t = error.flatten(2)
    a = LIPSCHITZ * (F.linear(t, b.abs()) + F.linear(t * x.flatten(2).abs(), c.abs()))
    source = (a * valid[..., None]).transpose(1, 2)
    radius = F.conv1d(source, layer.boundaries.weight.abs(), padding=1).transpose(1, 2)
    final = model.output.weight[:2] @ layer.finish.weight
    return F.linear(a + LIPSCHITZ * radius, final.abs()) * valid[..., None]


def rounded(x):
    y = np.asarray(x)
    if not np.isfinite(y).all() or np.max(np.abs(y)) > 65504:
        raise ValueError("Nonfinite or exceptional endpoint rounding")
    return y.astype("f2").astype("f")


def pairs(y, width):
    left, right = y[:, :, 0], y[:, :, 1]
    end = np.pad(right, ((0, 0), (0, width - 1)), constant_values=-np.inf)
    return (
        left[:, :, None] + np.lib.stride_tricks.sliding_window_view(end, width, axis=1)
    ).reshape(len(y), -1)


def candidate(y):
    w = min(30, y.shape[1])
    idx = pairs(rounded(y), w).argmax(1)
    return idx


def certify(y, r):
    """Sufficient condition, using the same rounding, summation and lexicographic ties."""
    if r.shape != y.shape or y.ndim != 3 or y.shape[2] != 2 or not (r >= 0).all():
        raise ValueError("Endpoint bounds must be componentwise nonnegative")
    width = min(30, y.shape[1])
    low = pairs(rounded(y - r), width)
    high = pairs(rounded(y + r), width)
    i = np.arange(len(y))
    j = low.argmax(1)
    high[i, j] = -np.inf
    alt = high.argmax(1)
    best = low[i, j]
    other = high[i, alt]
    return j, (best > other) | ((best == other) & (j < alt))


def dominates(truth, predicted, radius):
    return (torch.abs(truth - predicted) - radius).amax().item()


def first_pass(code, certified, levels=DENSITIES):
    """First proof per question. Use zero as the unproved sentinel."""
    if code.shape != certified.shape or code.ndim != 2 or len(code) != len(levels):
        raise ValueError("Unexpected level trace")
    yes = certified.any(0)
    idx = certified.argmax(0)
    selected = code[idx, np.arange(code.shape[1])]
    if np.any(certified & (code != selected[None])):
        raise ValueError("Contradictory claims across levels")
    return np.where(yes, np.asarray(levels)[idx], 0)
