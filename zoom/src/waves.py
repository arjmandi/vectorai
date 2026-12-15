"""Directed exponentially decaying evidence on a one-dimensional source."""

import heapq

import numpy as np
from scipy.signal import lfilter

HALFLIFE = np.array([2.0, 10.0, 64.0])
WEIGHTS = np.array([1.0, 0.50, 0.125])


def trace(events, half, reverse=False):
    """Solve the impulsive first-order equation on every integer site."""
    source = np.asarray(events)
    if half <= 0 or not np.isfinite(half):
        raise ValueError("Invalid half-life")
    decay = 2.0 ** (-1.0 / half)
    x = source[..., ::-1] if reverse else source
    dtype = np.result_type(np.float32, source.dtype)
    f = lfilter(np.ones(1, dtype), np.array([1.0, -decay], dtype), x, axis=-1)
    return f[..., ::-1] if reverse else f


def dense(left, right, center=None):
    """Direction-sensitive solution. All controls use nonnegative impulses."""
    a = np.asarray(left)
    b = np.asarray(right)
    if a.shape != b.shape or not a.size or a.ndim == 0:
        raise ValueError("Need equal nonempty channels")
    c = a + b if center is None else np.asarray(center)
    if c.shape != a.shape or not all((np.isfinite(x) & (x >= 0)).all() for x in (a, b, c)):
        raise ValueError("All impulses must be finite and nonnegative")
    forward = sum(w * trace(a, h) for w, h in zip(WEIGHTS, HALFLIFE, strict=True))
    backward = sum(w * trace(b, h, True) for w, h in zip(WEIGHTS, HALFLIFE, strict=True))
    return c + forward + backward + 0.125 * forward * backward


def sparse_top(n, sites, impulse, k=1):
    """Exact in real arithmetic. Only create states at events and requested neighboring sites.

    Return winning addresses and their scores. Use the same tie order as a stable descending
    sort. For each unresolved gap keep its maximum at an endpoint in a priority queue.
    """
    idx = np.asarray(sites, dtype=np.int64)
    x = np.asarray(impulse, dtype="d")
    if (
        not isinstance(n, (int, np.integer))
        or not isinstance(k, (int, np.integer))
        or not 1 <= k <= n
        or idx.ndim != 1
    ):
        raise ValueError("Need a positive domain and a feasible request")
    if len(idx) and (idx[0] < 0 or idx[-1] >= n or (np.diff(idx) <= 0).any()):
        raise ValueError("Impulse addresses must be strictly increasing inside the source")
    if x.shape != (len(idx), 3) or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Expected three nonnegative impulse channels")
    if not len(idx):
        return np.arange(k), np.zeros(k), 0
    count = len(idx)
    gap = np.exp2(-np.diff(idx)[:, None] / HALFLIFE)
    forward = np.empty((count, 3))
    backward = np.empty_like(forward)
    forward[0] = x[0, 0]
    backward[-1] = x[-1, 1]
    for j in range(1, count):
        forward[j] = x[j, 0] + forward[j - 1] * gap[j - 1]
        backward[-1 - j] = x[-1 - j, 1] + backward[-j] * gap[-j]
    f = forward @ WEIGHTS
    b = backward @ WEIGHTS
    score = x[:, 2] + f + b + 0.125 * f * b
    # Active intervals include positive jumps at endpoints only. Splitting at a
    # reported maximum can create a new exposed endpoint inside an empty gap.
    heap = [(-s, int(i), j, 0, 0) for j, (s, i) in enumerate(zip(score, idx, strict=True))]
    ledger = len(heap)
    heapq.heapify(heap)

    def value(j, pos):
        nonlocal ledger
        ledger += 1
        left = 0.0 if j < 0 else (forward[j] * np.exp2(-(pos - idx[j]) / HALFLIFE)) @ WEIGHTS
        right = (
            0.0
            if j + 1 == count
            else (backward[j + 1] * np.exp2(-(idx[j + 1] - pos) / HALFLIFE)) @ WEIGHTS
        )
        return float(left + right + 0.125 * left * right)

    def push(j, a, z):
        if a > z:
            return
        s = value(j, a)
        t = value(j, z) if z > a else s
        winner = a if s >= t else z
        heapq.heappush(heap, (-max(s, t), winner, j, a, z))

    # For rank one, the point before the first event and the point after the last
    # cannot beat a positive endpoint. Include the first site in the all-zero case.
    if k == 1:
        if not score.max():
            return np.array([0]), np.array([0.0]), ledger
    else:
        for j in range(-1, count):
            push(
                j, 0 if j < 0 else int(idx[j] + 1), n - 1 if j == count - 1 else int(idx[j + 1] - 1)
            )
    result = []
    while len(result) < k:
        s, i, j, a, z = heapq.heappop(heap)
        result.append((i, -s))
        if (a or z or j < 0) and len(result) < k:
            push(j, a + int(a == i), z - int(z == i))
    return np.array([x[0] for x in result]), np.array([x[1] for x in result]), ledger
