"""Optimizing visible credits under several cumulative word limits."""

from dataclasses import dataclass

import numpy as np

from .quotation_flow import engine, floats, intervals, totals
from .route import grid
from .window_flow import ids


@dataclass
class Visit:
    order: np.ndarray
    masks: np.ndarray
    value: np.ndarray
    envelope: np.ndarray


def validate(cost, cap, masks):
    z = totals(cost)
    m = np.asarray(masks)
    if (
        m.dtype.kind not in "iu"
        or np.any(m < 0)
        or m.shape[-1] != len(cap)
        or np.any(m >= len(z))
        or np.any(m[..., -1] != len(z) - 1)
        or np.any(m[..., :-1] & ~m[..., 1:])
        or np.any(z[m] > cap)
    ):
        raise ArithmeticError("Invalid nested quotation schedule")


def search(cost, cap, x):
    """Optimal permutation. Also optimal over nested schedules if values are monotone."""
    cost, cap = ids(cost), ids(cap)
    s = floats(x)
    n = 1 << len(cost)
    if s.ndim < 1 or s.shape[-1] != n or n > 65536:
        raise ValueError("Expected the complete utility table")
    order, masks, value, best = engine().incremental(cost, cap, s.reshape(-1, n))
    prefix = s.shape[:-1]
    masks = masks.reshape(*prefix, len(cap))
    validate(cost, cap, masks)
    score = np.take_along_axis(s, masks, -1).sum(-1)
    if not np.allclose(score, value.reshape(prefix), rtol=1.0e-10, atol=1.0e-10):
        raise ArithmeticError("Inconsistent traceback")
    return Visit(
        order.reshape(*prefix, len(cost)),
        masks,
        value.reshape(prefix),
        best.reshape(*prefix, len(cap)),
    )


def ordered(cost, cap, order):
    cost, cap = ids(cost), ids(cap)
    x = np.asarray(order)
    if (
        x.ndim < 1
        or x.shape[-1] != len(cost)
        or x.dtype.kind not in "iu"
        or not np.all(np.sort(x, axis=-1) == np.arange(len(cost)))
    ):
        raise ValueError("Each quotation should enter exactly once")
    length = cost[x].cumsum(-1)
    enabled = length[..., None, :] <= cap[:, None]
    masks = (enabled * (1 << x[..., None, :])).sum(-1)
    validate(cost, cap, masks)
    return masks


def greedy(cost, values):
    x = np.asarray(values, float)
    c = np.asarray(cost)
    if (
        x.ndim != 1
        or c.ndim != 1
        or len(x) != 1 << len(c)
        or np.any(c <= 0)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Check values and run sizes")
    flag = 1 << np.arange(len(c))
    m = 0
    order = []
    for _ in range(len(c)):
        gain = (x[m | flag] - x[m]) / c
        j = np.where(flag & m, -np.inf, gain).argmax()
        order.append(j)
        m |= flag[j]
    return np.array(order)


def contiguous(cost, cap, x):
    """Allow waiting and arbitrary jumps. Works even if extension reduces a score."""
    cost, cap = ids(cost), ids(cap)
    r = len(cost)
    score = grid(x)
    if (
        score.shape[-1] != r
        or (cost <= 0).any()
        or not len(cap)
        or cap[0] < 0
        or cap[-1] < cost.sum()
        or (np.diff(cap) < 0).any()
    ):
        raise ValueError("Check spacing")
    v = score.reshape(-1, r, r)
    n = len(v)
    index = np.arange(n)
    bits = intervals(r)
    sizes = totals(cost)[bits]
    previous = np.zeros_like(v)
    trace = []
    for c in cap:
        s = np.where((bits > 0) & (sizes <= c), v + previous, -np.inf)
        trace.append(s)
        a = np.maximum.accumulate(s[:, ::-1, :], axis=1)[:, ::-1, :]
        previous = np.maximum(np.maximum.accumulate(a, axis=2), 0.0)
    masks = np.zeros((n, len(cap)), np.int32)
    masks[:, -1] = (1 << r) - 1
    for t in range(len(cap) - 2, -1, -1):
        parent = masks[:, t + 1, None, None]
        table = np.where((bits & ~parent) == 0, trace[t], -np.inf).reshape(n, -1)
        q = table.argmax(-1)
        masks[:, t] = np.where(table[index, q] >= 0, bits.ravel()[q], 0)
    output = masks.reshape(*score.shape[:-2], len(cap))
    validate(cost, cap, output)
    return output, trace[-1][:, 0, -1].reshape(score.shape[:-2])
