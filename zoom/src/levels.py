"""A single, auditable price field for complete sets of source evidence.

The Python implementation is a readable reference for interval-valued requirements.
It is independent of the batch compiler in native/levels.cpp. Coordinates are half open.
"""

from dataclasses import dataclass

import numpy as np


def _arrays(cost, spans, weights, bias=None):
    c = np.asarray(cost, "d")
    a = np.asarray(spans)
    p = np.asarray(weights, "d")
    b = np.zeros_like(c) if bias is None else np.asarray(bias, "d")
    if c.ndim != 1 or not len(c) or not np.isfinite(c).all() or np.any(c <= 0):
        raise ValueError("Source prices must be positive and finite")
    if a.size == 0:
        a = np.empty((0, 2), int)
    if a.ndim != 2 or a.shape[1] != 2 or a.dtype.kind not in "iu" or p.shape != (len(a),):
        raise ValueError("Expected integer intervals with one weight each")
    if np.any(a[:, 0] < 0) or np.any(a[:, 1] > len(c)) or np.any(a[:, 0] >= a[:, 1]):
        raise ValueError("Invalid source interval")
    if (p < 0).any() or not np.isfinite(p).all() or b.shape != c.shape or not np.isfinite(b).all():
        raise ValueError("Expected nonnegative finite rewards and finite unary values")
    return c, a.astype(int, copy=False), p, b


def fragments(n, price, boundaries=()):
    """Subtract a constant per contiguous run, without bridging boundaries."""
    if not isinstance(n, (int, np.integer)) or n < 1 or price < 0 or not np.isfinite(price):
        raise ValueError("Invalid run price or source size")
    ends = np.setdiff1d(np.arange(1, n), list(boundaries))
    return (
        np.column_stack([ends - 1, ends + 1]),
        np.full(len(ends), price),
        np.full(n, -float(price)),
    )


def utility(mask, spans, weights, bias=None):
    z = np.asarray(mask, bool)
    if z.ndim != 1:
        raise ValueError("Expected one display")
    a = np.asarray(spans, int).reshape(-1, 2)
    miss = np.r_[0, np.cumsum(~z)]
    ok = miss[a[:, 0]] == miss[a[:, 1]]
    return float(np.asarray(weights)[ok].sum() + (0 if bias is None else np.asarray(bias)[z].sum()))


def _select(value, a, p):
    """Suffix recurrence. Only the start of the final contiguous run matters."""
    n = len(value)
    end = [[] for _ in range(n + 1)]
    for (i, j), q in zip(a, p, strict=True):
        end[j].append((i, q))
    # Cells l = 0,...,r-1 assume [l,r) has just been chosen. Adjacent runs can
    # always merge since a complete edge can never have negative reward.
    score = np.zeros(n + 1)
    parent = np.full(n + 1, -1, int)
    suffix = np.empty(n)
    for r in range(1, n + 1):
        suffix[r - 1] = score[r - 1]
        suffix[:r] += value[r - 1]
        for i, q in end[r]:
            suffix[: i + 1] += q
        s = suffix[:r].argmax()
        if suffix[s] > score[r - 1]:
            score[r] = suffix[s]
            parent[r] = s
        else:
            score[r] = score[r - 1]
    sel = np.zeros(n, bool)
    r = n
    while r > 0:
        start = parent[r]
        if start < 0:
            r -= 1
        else:
            sel[start:r] = True
            r = start
    return sel


def choose(cost, spans, weights, price, bias=None):
    c, a, p, b = _arrays(cost, spans, weights, bias)
    if not np.isfinite(price):
        raise ValueError("Invalid unit price")
    return _select(b - price * c, a, p)


@dataclass(frozen=True)
class Field:
    level: np.ndarray
    calls: int
    depth: int

    def reveal(self, price, include_ties=True):
        if not np.isfinite(price):
            raise ValueError("Invalid price")
        return self.level >= price if include_ties else self.level > price

    def order(self):
        return np.argsort(-self.level, kind="stable")

    def trajectory(self, time):
        if not np.isfinite(time) or time < 0:
            raise ValueError("Expected nonnegative solver time")
        return -np.expm1(-time) * self.level


def solve(cost, spans, weights, bias=None, rtol=1.0e-13):
    """Break apart a tied display only if a strict improvement exists at its chord."""
    c, a, p, b = _arrays(cost, spans, weights, bias)
    if not 0 <= rtol < 1:
        raise ValueError("Invalid tolerance")
    n = len(c)
    level = np.zeros(n)
    tasks = [(np.arange(n), a, p, 1)]
    calls = depth = 0
    while tasks:
        ix, edges, weight, d = tasks.pop()
        calls += 1
        depth = max(depth, d)
        v = b[ix]
        charge = c[ix]
        g = (weight.sum() + v.sum()) / charge.sum()
        if len(ix) == 1:
            level[ix] = g
            continue
        selected = _select(v - g * charge, edges, weight)
        gap = utility(selected, edges, weight, v - g * charge)
        if not selected.any() or selected.all() or gap <= rtol * (weight.sum() + np.abs(v).sum()):
            level[ix] = g
            continue
        project = np.r_[0, np.cumsum(selected)]
        inside = project[edges]
        outside = edges - inside
        # A requirement that crosses the split follows the lower level. Once
        # high units are known, only its unselected members are still required.
        low = outside[:, 1] > outside[:, 0]
        tasks.append((ix[selected], inside[~low], weight[~low], d + 1))
        tasks.append((ix[~selected], outside[low], weight[low], d + 1))
    return Field(level, calls, depth)


@dataclass(frozen=True)
class Audit:
    load: np.ndarray
    residual: float
    gap: float
    balance: float


def audit(level, cost, spans, weights, bias=None):
    """Positive interval mass is routed only to minimum-level sites.

    Within an equal level, the minimal sites belonging to an interval are consecutive.
    Earliest right endpoint first meets all site demands if they are feasible.
    Surplus is still routed to legal sites so the a posteriori bound remains valid.
    """
    import heapq

    c, a, p, b = _arrays(cost, spans, weights, bias)
    u = np.asarray(level, "d")
    if u.shape != c.shape or not np.isfinite(u).all():
        raise ValueError("Invalid level values")
    demand = c * u - b
    load = np.zeros_like(c)
    events = [[] for _ in c]
    for k, ((i, j), mass) in enumerate(zip(a, p, strict=True)):
        where = np.flatnonzero(u[i:j] == u[i:j].min()) + i
        events[where[0]].append((int(where[-1]), k, float(mass)))
    queue = {}
    for i, z in enumerate(u):
        heap = queue.setdefault(z, [])
        for event in events[i]:
            heapq.heappush(heap, event)
        while heap and (load[i] < demand[i] or heap[0][0] == i):
            deadline, key, left = heapq.heappop(heap)
            assert deadline >= i
            take = left if deadline == i else min(max(0.0, demand[i] - load[i]), left)
            load[i] += take
            if left > take:
                heapq.heappush(heap, (deadline, key, left - take))
                break
    if any(queue.values()):
        raise ArithmeticError("Some evidence was not routed")
    residual = load - demand
    return Audit(
        load,
        float(np.abs(residual).sum()),
        float(0.5 * (residual**2 / c).sum()),
        float(load.sum() - p.sum()),
    )
