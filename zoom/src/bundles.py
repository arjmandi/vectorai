"""A progressive sequence of whole supporting passages for nonconcave utility paths."""

import heapq
from dataclasses import dataclass

import numpy as np


def envelope(cost, value):
    """Vertices of the least concave majorant in increasing cost order."""
    c = np.asarray(cost, dtype=float)
    u = np.asarray(value, dtype=float)
    if (
        c.ndim != 1
        or c.shape != u.shape
        or not len(c)
        or not np.isfinite(c + u).all()
        or np.any(np.diff(c) <= 0)
        or np.any(np.diff(u) < -1e-10)
    ):
        raise ValueError("Expected increasing costs and nondecreasing utility")
    stack = []
    for k in range(len(c)):
        while len(stack) > 1:
            i, j = stack[-2:]
            # Remove an interior point below the chord, keep equal slopes to reduce waste.
            left = (u[j] - u[i]) * (c[k] - c[j])
            right = (u[k] - u[j]) * (c[j] - c[i])
            if left >= right:
                break
            stack.pop()
        stack.append(k)
    return stack


@dataclass
class Allocation:
    sizes: np.ndarray
    cost: int
    budget: int
    value: float
    relaxation: float
    crossing: int


def path(costs, values, lengths, budgets, convexify=True):
    """One or more displays under integer budgets, each row starting at one passage.

    All columns are cumulative costs/values. Reveal the merged stream in order.
    If the final bundle does not fit we can still show its longest affordable prefix.
    This is exact for the relaxation. We report the integer solution's additive gap.
    """
    costs = np.asarray(costs)
    values = np.asarray(values, dtype=float)
    lengths = np.asarray(lengths, dtype=int)
    n, m = costs.shape
    if (
        not n
        or values.shape != (n, m)
        or lengths.shape != (n,)
        or not np.issubdtype(costs.dtype, np.integer)
        or (lengths < 1).any()
        or (lengths > m).any()
    ):
        raise ValueError("Invalid paths")
    if (costs[:, 0] <= 0).any():
        raise ValueError("Costs must be positive")
    segments = []
    for i, depth in enumerate(lengths):
        v = envelope(costs[i, :depth], values[i, :depth])
        if not convexify:
            v = list(range(depth))
        for a, b in zip(v[:-1], v[1:], strict=True):
            dc = int(costs[i, b] - costs[i, a])
            dv = float(values[i, b] - values[i, a])
            segments.append((-dv / dc, i, a, b, dc))
    if convexify:
        segments.sort()
    else:
        # Only the next one-step move of a row is allowed until it is consumed.
        heap = [s for s in segments if s[2] == 0]
        heapq.heapify(heap)
        lookup = {(s[1], s[2]): s for s in segments}
        segments = []
        while heap:
            part = heapq.heappop(heap)
            segments.append(part)
            if (nxt := lookup.get((part[1], part[3]))) is not None:
                heapq.heappush(heap, nxt)
    start = int(costs[:, 0].sum())
    cumulative = np.r_[start, start + np.cumsum([t[-1] for t in segments], dtype="i8")]
    out = []
    rows = np.arange(n)
    for target in budgets:
        if target != int(target) or target < start:
            raise ValueError("Budget cannot cover one item per row")
        count = int(np.searchsorted(cumulative, target, side="right") - 1)
        size = np.ones(n, dtype=int)
        for _, i, a, b, _ in segments[:count]:
            assert size[i] == a + 1
            size[i] = b + 1
        limit = values[rows, size - 1].sum()
        crossing = 0
        if count < len(segments):
            rate, i, a, b, dc = segments[count]
            room = int(target - cumulative[count])
            limit -= rate * room
            last = np.searchsorted(costs[i, : b + 1], costs[i, a] + room, side="right")
            assert a + 1 <= last <= b
            size[i] = last
            crossing = b - a
        actual = int(costs[rows, size - 1].sum())
        value = values[rows, size - 1].sum()
        assert actual <= target
        if convexify:
            assert value <= limit + 1e-8
        out.append(
            Allocation(
                size,
                actual,
                int(target),
                float(value),
                float(limit) if convexify else None,
                crossing,
            )
        )
    return out


def likelihood(prob, order, valid):
    """Independent inclusions, conditioned on at least one source being needed.

    Use every valid candidate in the denominator, even beyond the display cap.
    """
    p = np.asarray(prob, "d")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected probabilities")
    q = np.take_along_axis(np.where(valid, p, 0.0), order, axis=1)
    log = np.log1p(-np.minimum(q, 1.0 - 1.0e-14))
    prefix = log.cumsum(1)
    suffix = np.cumsum(log[:, ::-1], axis=1)[:, ::-1] - log
    total = prefix[:, -1:]
    denom = np.maximum(-np.expm1(total), 1e-15)
    hit = -np.expm1(prefix) / denom
    complete = hit * np.exp(suffix)
    recall = np.cumsum(q, axis=1) / np.maximum(q.sum(axis=1, keepdims=True), 1e-15)
    return dict(hit=hit, complete=complete, recall=recall)
