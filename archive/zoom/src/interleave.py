"""Nested top sets minimizing worst normalized mass loss after prefix verification.

Inputs are masses. Only known scores and upper bounds on unread scores are needed.
See THEORY.md for the two-chain reduction and adversary. Sorting ties by input order.
"""

from dataclasses import dataclass
from operator import index

import numpy as np


@dataclass(frozen=True)
class Plan:
    order: np.ndarray
    loss: np.ndarray
    risks: np.ndarray


def prefix(x):
    return np.column_stack([np.zeros(len(x)), np.cumsum(x, axis=1)])


def cells(a, b, ratio):
    """Both arrays in descending order. Entry i,j is the exact worst loss at the cut."""
    n, m = a.shape
    h = b.shape[1]
    paid, upper = prefix(a), prefix(b)
    mass = paid[:, m] + ratio * upper[:, h]
    risk = {}
    for j in range(h + 1):
        pool = np.column_stack([a, ratio * b[:, :j]])
        p = prefix(np.sort(pool, axis=1)[:, ::-1])
        for i in range(1, m + 1):
            k = i + j
            selected = paid[:, i] + ratio * upper[:, j]
            worst = np.zeros(n)
            for s in range(min(k, h - j) + 1):
                bonus = upper[:, j + s] - upper[:, j]
                val = (p[:, k - s] + bonus - selected) / (mass + (1 - ratio) * bonus)
                worst = np.maximum(worst, val)
            risk[i, j] = np.minimum(worst, 1.0)
    return risk


def solve(known, unseen, ratio, depths=None):
    """Return original column IDs in a single nested order, first answer already checked."""
    x, y = np.asarray(known, "d"), np.asarray(unseen, "d")
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[1] < 1:
        raise ValueError("Mass arrays need rows and at least one verified answer")
    if not (
        np.isfinite(x).all()
        and np.isfinite(y).all()
        and (x > 0).all()
        and (y > 0).all()
        and 0 <= ratio <= 1
    ):
        raise ValueError("Expect positive finite masses and a common ratio in [0,1]")
    n, m = x.shape
    h = y.shape[1]
    size = m + h
    targets = set(range(1, size + 1)) if depths is None else {index(t) for t in depths}
    if not targets or min(targets) < 1 or max(targets) > size:
        raise ValueError("Requests must be nonempty and fall within the shortlist")
    pa = np.argsort(-x, axis=1, kind="stable")
    pb = np.argsort(-y, axis=1, kind="stable")
    a = np.take_along_axis(x, pa, 1)
    b = np.take_along_axis(y, pb, 1)
    if h and (a[:, 0] < b[:, 0]).any():
        raise ValueError("Verify the first answer before choosing a reading order")
    nodes = cells(a, b, ratio)
    path = {(0, 0): np.zeros(n)}
    prev = {}
    for i in range(1, m + 1):
        for j in range(h + 1):
            vertical = path.get((i - 1, j))
            horizontal = path.get((i, j - 1))
            if horizontal is None:
                from_known = np.ones(n, bool)
                best = vertical
            elif vertical is None:
                from_known = np.zeros(n, bool)
                best = horizontal
            else:
                from_known = vertical < horizontal
                best = np.minimum(horizontal, vertical)
            prev[i, j] = from_known
            path[i, j] = np.maximum(best, nodes[i, j]) if i + j in targets else best
    found = np.empty((n, size), int)
    risks = np.empty((n, size))
    row = np.arange(n)
    i, j = np.full(n, m), np.full(n, h)
    for k in range(size, 0, -1):
        for u in range(max(1, k - h), min(m, k) + 1):
            v = k - u
            idx = row[i == u]
            if not len(idx):
                continue
            assert np.all(j[idx] == v)
            risks[idx, k - 1] = nodes[u, v][idx]
            take = prev[u, v][idx]
            left, right = idx[take], idx[~take]
            found[left, k - 1] = pa[left, u - 1]
            if v:
                found[right, k - 1] = m + pb[right, v - 1]
            else:
                assert not len(right)
        i -= found[:, k - 1] < m
        j -= found[:, k - 1] >= m
    assert np.all(i == 0) and np.all(j == 0)
    return Plan(found, path[m, h], risks)
