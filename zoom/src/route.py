"""Expand a contiguous view of the offered text under arbitrary numerical interval scores."""

from dataclasses import dataclass

import numpy as np


def grid(x):
    v = np.asarray(x, float)
    if v.ndim < 2 or v.shape[-1] != v.shape[-2] or v.shape[-1] < 1 or not np.isfinite(v).all():
        raise ValueError("Check square interval scores")
    return v


def at(score, starts):
    """The last axis contains progressively wider positions, starting at width one."""
    s = grid(score)
    k = s.shape[-1]
    path = np.asarray(starts)
    step = np.arange(k)
    if (
        path.ndim < 1
        or path.shape[-1] != k
        or path.dtype.kind not in "iu"
        or np.any(path < 0)
        or np.any(path >= k - step)
    ):
        raise ValueError("Check route")
    base = np.broadcast_shapes(path.shape[:-1], s.shape[:-2])
    s = np.broadcast_to(s, (*base, k, k))
    path = np.broadcast_to(path, (*base, k))
    flat = path.reshape(-1, k).astype(np.int64)
    x = s.reshape(-1, k, k)
    return x[np.arange(len(x))[:, None], flat, flat + step].reshape(*base, k)


def validate(starts):
    change = np.diff(np.asarray(starts).astype(np.int64), axis=-1)
    if not ((change == 0) | (change == -1)).all() or np.any(np.asarray(starts)[..., -1] != 0):
        raise ValueError("A previously visible block was dropped")


def independent(x):
    s = grid(x)
    return np.stack([s.diagonal(i, -2, -1).argmax(-1) for i in range(s.shape[-1])], -1)


def greedy(x):
    s = grid(x)
    k = s.shape[-1]
    score = s.reshape(-1, k, k)
    row = np.arange(len(score))
    i = score.diagonal(0, -2, -1).argmax(-1)
    path = [i]
    for w in range(1, k):
        lo = np.maximum(0, i - 1)
        hi = np.minimum(i, k - 1 - w)
        earlier = score[row, lo, lo + w] >= score[row, hi, hi + w]
        i = np.where(earlier, lo, hi)
        path.append(i)
    return np.stack(path, 1).reshape(*s.shape[:-2], k)


@dataclass
class Choice:
    starts: np.ndarray
    value: np.ndarray


def solve(x, risk=False):
    """Solve for each whole interval from the best of its two shorter children."""
    s = grid(x)
    k = s.shape[-1]
    v = s.reshape(-1, k, k)
    table = v.diagonal(0, -2, -1)
    if risk:
        table = table.max(-1, keepdims=True) - table
    trace = []
    for w in range(1, k):
        cell = v.diagonal(w, -2, -1)
        a, b = table[:, :-1], table[:, 1:]
        if risk:
            gap = cell.max(-1, keepdims=True) - cell
            lo, hi = np.maximum(gap, a), np.maximum(gap, b)
            trace.append(hi < lo)
            table = np.minimum(lo, hi)
        else:
            trace.append(a < b)
            table = cell + np.maximum(a, b)
    where = np.zeros(len(v), np.int64)
    back = [where]
    ids = np.arange(len(v))
    for later in trace[::-1]:
        where = where + later[ids, where]
        back.append(where)
    result = np.stack(back[::-1], axis=1).reshape(*s.shape[:-2], k)
    return Choice(result, table[:, 0].reshape(s.shape[:-2]))


def defects(scores, tol=1.0e-7):
    """Violations and violations per valid extension. Diagonal intervals are nonempty."""
    v = grid(scores)
    k = v.shape[-1]
    parents = v[..., :-1, 1:]
    left = v[..., :-1, :-1]
    right = v[..., 1:, 1:]
    bad = np.triu((parents + tol < left).astype(np.int32) + (parents + tol < right))
    return bad.sum((-2, -1)), k * (k - 1)


def lexical(count, weight, rho):
    """Return all contiguous scores for any number of term-weight profiles."""
    c = np.asarray(count)
    w = np.asarray(weight, float)
    if (
        c.ndim != 2
        or c.dtype.kind not in "iu"
        or min(c.shape) < 1
        or np.any(c < 0)
        or not (0 <= rho <= 1)
        or w.ndim != 2
        or w.shape[1] != c.shape[1]
    ):
        raise ValueError("Check term counts")
    k = len(c)
    a, b = np.triu_indices(k)
    ptr = np.vstack([np.zeros((1, c.shape[1]), np.int64), c.cumsum(0, dtype=np.int64)])
    n = ptr[b + 1] - ptr[a]
    if rho == 1:
        rate = n
    elif rho == 0:
        rate = n > 0
    else:
        lookup = np.cumsum(rho ** np.arange(n.max(initial=0) + 1))
        rate = np.where(n, lookup[n - 1], 0.0)
    out = np.zeros((len(w), k, k))
    out[:, a, b] = w @ rate.T
    return out


def words(count, vertex, edge):
    """Sum word and immediate-neighbor probabilities, excluding outgoing edges."""
    v = np.asarray(vertex)
    w = np.asarray(edge)
    if v.shape != w.shape or v.ndim != 2 or v.shape[1] != count.sum() or (count <= 0).any():
        raise ValueError("Invalid word observations")
    ptr = np.r_[0, count.cumsum()]
    base = np.pad((v + w).cumsum(1), ((0, 0), (1, 0)))[:, ptr]
    return np.triu(base[:, None, 1:] - base[:, :-1, None] - w[:, None, ptr[1:] - 1])
