"""Exact predecessor sets for finite binary inputs, including isolated ties on affine paths."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np


def integral(row):
    """Rescale finite binary values by one shared power of two, retaining every bit."""
    parts = [float(x).as_integer_ratio() for x in row]
    scale = max(b for a, b in parts)
    return [a * (scale // b) for a, b in parts]


def one(score, rate):
    """Predecessor masks at zero, on every open segment, at every crossing, and at one."""
    m = len(score)
    values = integral([*score, *rate])
    a, b = values[:m], values[m:]
    out = []
    for i in range(m):
        start = near = end = 0
        events = {}
        for j in range(m):
            if i == j:
                continue
            u = a[j] - a[i]
            v = b[j] - b[i]
            flag = 1 << j
            if u > 0 or u == 0 and j < i:
                start |= flag
            if u > 0 or u == 0 and (v > 0 or v == 0 and j < i):
                near |= flag
            if u + v > 0 or u + v == 0 and j < i:
                end |= flag
            if u * (u + v) < 0:
                t = Fraction(-u, v)
                turn = events.setdefault(t, [0, 0])
                # Crossing the tie toggles the comparison once. Exactly at the
                # tie, use input index instead of slope.
                if (u > 0) != (j < i):
                    turn[0] |= flag
                turn[1] |= flag
        row = [start, near]
        for t in sorted(events):
            tie, after = events[t]
            row.append(near ^ tie)
            near ^= after
            row.append(near)
        row.append(end)
        # Preserve the endpoint at zero. Other repeated comparisons never
        # affect existential membership or the final dominance time.
        out.append(list(dict.fromkeys(row)))
    return out


def overlaps(score, rate):
    y = np.asarray(score)
    v = np.asarray(rate)
    if (
        y.ndim != 2
        or y.shape != v.shape
        or not 1 <= y.shape[1] <= 8
        or not len(y)
        or not np.isfinite(y).all()
        or not np.isfinite(v).all()
    ):
        raise ValueError("Check affine scores")
    n, m = y.shape
    out = np.zeros((n, m, 2 * m + 1), "u1")
    maximum = 1
    for i in range(n):
        for j, row in enumerate(one(y[i], v[i])):
            out[i, j] = row[0]
            out[i, j, : len(row)] = row
            maximum = max(maximum, len(row))
    return out[:, :, :maximum]


def pack(mask):
    return np.packbits(mask, axis=1, bitorder="little")[:, 0]


def needed(path, depth):
    if not 1 <= depth <= path.shape[1]:
        raise ValueError("Check inspection depth")
    return (np.bitwise_count(path) < depth).any(2)


def still(path, depth, paid):
    """Every uninspected site that changes a requested top-k view when added alone."""
    if (
        path.ndim != 3
        or path.dtype != np.uint8
        or paid.shape != path.shape[:2]
        or paid.dtype != bool
        or not 1 <= depth <= path.shape[1] <= 8
    ):
        raise ValueError("Invalid paid set or rank depth")
    before = path & pack(paid)[:, None, None]
    return ~paid & (np.bitwise_count(before) < depth).any(2)


@dataclass
class Required:
    target: np.ndarray
    question: np.ndarray
    conservative: np.ndarray
    exact: np.ndarray


def deadlines(path, step, k):
    """Diagnostic deadlines for a chosen schedule. Depends on the full responses."""
    if (
        step.shape != path.shape[:2]
        or step.dtype.kind not in "ui"
        or step.min() < 0
        or np.any((step == 0).sum(1) < k)
    ):
        raise ValueError("Invalid opening or step table")
    target = needed(path, k)
    late = np.where(target, step, 0).max(1)
    times = np.sort(step, axis=1)
    active = step == 0
    direct = np.where(still(path, k, active), step, 0)
    unresolved = direct > 0
    result = np.zeros_like(step)
    for h in range(k, step.shape[1]):
        moment = times[:, h, None]
        current = still(path, k, step <= moment)
        result = np.where(unresolved & ~current, moment, result)
        unresolved = current
    if (
        unresolved.any()
        or np.any(result > direct)
        or not np.array_equal(result[target], step[target])
    ):
        raise ArithmeticError("Inconsistent witness timing")
    return Required(target, late, direct, result)


def schedule(priority, opener, k, universal=False):
    """Start with k paid sites. Then sort by forecast, optionally round-robin by depth."""
    y = np.asarray(priority, "d")
    a = np.asarray(opener)
    if (
        y.ndim != 2
        or not len(y)
        or not 1 <= k <= y.shape[1] <= 8
        or a.dtype.kind not in "iu"
        or a.shape != (len(y),)
        or min(a) < 0
        or max(a) >= y.shape[1]
        or not np.isfinite(y).all()
    ):
        raise ValueError("Check score or mandatory opening")
    p = y.copy()
    p[np.arange(len(y)), a] = np.inf
    rank = np.argsort(np.argsort(-p, axis=1, kind="stable"), axis=1, kind="stable")
    if universal:
        return np.maximum(rank - k + 1, 0)
    i, j = np.nonzero(rank >= k)
    out = np.zeros_like(y, "i")
    order = np.argsort(-p[i, j], kind="stable")
    out[i[order], j[order]] = np.arange(1, len(i) + 1)
    return out
