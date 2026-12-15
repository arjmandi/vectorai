"""Counterfactual of suppressing whole addresses in a fixed attention head."""

import re
from dataclasses import dataclass

import numpy as np


def assign(text, offsets, prefix=0):
    """First overlapping nonwhite address. -1 means the token belongs to no displayed word."""
    spans = np.array([m.span() for m in re.finditer(r"\S+", text)], dtype=int)
    raw = np.asarray(offsets, dtype=int)
    if (
        len(spans) == 0
        or raw.ndim != 2
        or raw.shape[1] != 2
        or not len(raw)
        or np.any(raw[:, 0] > raw[:, 1])
        or raw.min() < 0
        or raw.max() > len(text) + prefix
        or prefix < 0
    ):
        raise ValueError("Invalid source offsets")
    left, right = (raw - prefix).T
    pos = np.searchsorted(spans[:, 1], left, side="right")
    mask = (pos < len(spans)) & (right > left) & (spans[np.minimum(pos, len(spans) - 1), 0] < right)
    return np.where(mask, pos, -1), len(spans)


def remaining(mass, time):
    """Probability still assigned to the suppressed group after lowering its logits."""
    a = np.asarray(mass, float)
    if not np.isfinite(a).all() or np.any((a < 0) | (a > 1)) or np.isnan(time) or time < 0:
        raise ValueError("Invalid mass or time")
    v = np.exp(-time) * a
    return np.divide(v, (1.0 - a) + v, where=(a < 1), out=np.ones_like(a))


@dataclass
class Change:
    probability: object
    movement: object
    head: object
    retries: int


def remove(score, value, owner, n):
    """Vectorized over heads. The final bucket belongs to no visible address.

    The caller supplies real torch tensors and nonempty outside support.
    Only a group with nearly all mass needs a second softmax.
    """
    import torch

    if (
        score.ndim != 2
        or value.ndim != 3
        or score.shape != value.shape[:2]
        or len(owner) != score.shape[1]
        or n < 1
        or score.shape[1] < 2
    ):
        raise ValueError("Misaligned attention tensors")
    h, length = score.shape
    d = value.shape[-1]
    if owner.ndim != 1 or owner.dtype != torch.int64:
        raise ValueError("Use one integer per token")
    # torch.index_add rejects any index outside [0,n].
    idx = torch.where(owner == -1, n, owner)
    a = torch.softmax(score, dim=1)
    head = (a[:, None, :] @ value)[:, 0]
    prob = a.new_zeros((n + 1, h))
    prob.index_add_(0, idx, a.T)
    moment = value.new_zeros((n + 1, h, d))
    moment.index_add_(0, idx, (a[:, :, None] * value).transpose(0, 1))
    w = prob[:n]
    change = (w[:, :, None] * head[None] - moment[:n]) / (1.0 - w[:, :, None]).clamp(min=1e-6)
    unstable = torch.nonzero(w >= 0.98)
    for i, k in unstable.tolist():
        include = owner != i
        if not include.any():
            raise ValueError("No probability mass can remain")
        # Center before accumulating. Nearly identical values otherwise cancel
        # after two rounded dot products.
        change[i, k] = torch.softmax(score[k, include], 0) @ (value[k, include] - head[k])
    return Change(w, torch.linalg.vector_norm(change, dim=-1), head, len(unstable))


def quantize(x):
    """Per-column symmetric in-memory storage, with exact zeros for unseen words."""
    x = np.asarray(x, "f")
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Invalid input to quantizer")
    radius = np.maximum(1e-6, np.abs(x).max(0)) / 127
    return np.rint(x / radius).clip(-127, 127).astype("i1"), radius
