"""Estimate a probability on distinct intervals, preserving support outside the shortlist."""

import numpy as np
from scipy.special import expit, softmax

from .coverage import OFFSETS


def features(centers, field, work, query, edges, meta):
    """Fixed local features for the presence and offset heads."""
    x = centers
    n, m = x.shape
    w = field[:, :, 0]
    doc = np.searchsorted(edges[1:], x, side="right")
    a, b = edges[doc], edges[doc + 1]
    cols = [field]

    def add(*v):
        for y in v:
            cols.append(np.broadcast_to(y, (n, m))[:, :, None])

    def scale(u):
        return u / (1.0e-5 + np.max(u, axis=1, keepdims=True))

    add(
        np.arange(m)[None],
        x - a,
        b - x,
        (x - a) / (b - a),
        b - a,
        scale(w),
        w / (1.0 + w.mean(1, keepdims=True)),
        w / (1.0 + w[:, -1:]),
        np.log(w + 1.0) - np.log(w[:, :1] + 1.0),
    )
    for j in (0, 1, 2, 3, 7, 15, 31, 63):
        add(w[:, j : j + 1] / (1.0 + w[:, :1]), w[:, j : j + 1])
    add(*(scale(field[:, :, j]) for j in range(1, 7)))
    side = field[:, :, 7:29].reshape(n, m, 11, 2)
    for u in [side[:, :, 6], side[:, :, 4:9].sum(2), side.sum(2)]:
        total = u.sum(2)
        add(total, scale(total), u[:, :, 0] / (1.0 + total), np.minimum(u[:, :, 0], u[:, :, 1]))
    for j in range(-2, 3):
        cols.append(meta[x + j])
    for u in [query, work[:, :3]]:
        cols.append(np.broadcast_to(u[:, None, :], (n, m, u.shape[1])))
    delta = x[:, :, None] - x[:, None, :]
    gap = np.abs(delta)
    same = doc[:, :, None] == doc[:, None, :]
    rank = np.arange(m)[None, None, :]
    for close in [gap <= 2, gap <= 5, gap <= 16, gap <= 128, same]:
        ok = close & same
        add(
            ok.sum(2),
            np.argmax(ok, axis=2),
            np.sum(ok * (rank < 8), axis=2),
            (ok * w[:, None, :]).sum(2) / (1.0 + w.sum(1, keepdims=True)),
        )
    y = np.concatenate(cols, axis=2, dtype="f")
    if not np.isfinite(y).all():
        raise ArithmeticError("Nonfinite features")
    return y


def multiplicity(centers, low, high):
    """How many different candidate windows could have reported each hypothesis?"""
    x = centers
    if ((x < low) | (x > high)).any() or x.ndim != 2:
        raise ValueError("Center outside the source")
    # Each compatible anchor is within four sentences, including the anchor itself.
    delta = x[:, None, :] - x[:, :, None]
    bins = np.stack([(delta == j).sum(2) for j in range(-4, 5)], axis=2)
    counts = np.pad(bins.cumsum(2), ((0, 0), (0, 0), (1, 0)))
    o, size = OFFSETS.T
    result = counts[:, :, o + 5] - counts[:, :, o + size - 1]
    if (result < 1).any():
        raise ArithmeticError("Coverage count must include self")
    return result


def distribution(
    logit, conditional, multiple, temp=1.0, length_temp=1.0, divide=1.0, normal="cap", bias=0.0
):
    if temp <= 0 or length_temp <= 0 or np.any(multiple <= 0):
        raise ValueError("Invalid scale")
    p = expit((logit + bias) / temp)
    length = softmax(conditional / length_temp, axis=2)
    v = p[:, :, None] * length / multiple**divide
    total = v.sum((1, 2), keepdims=True)
    if normal == "cap":
        v /= np.maximum(1.0, total)
    elif normal == "unit":
        v /= np.maximum(1.0e-15, total)
    elif normal != "raw":
        raise ValueError("Invalid scale")
    return v
