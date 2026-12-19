"""Exact four-way oracle offsets on the saved score table. No use in a service."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import lcm

import numpy as np

from .title_pair import Comparison, ceiling, check

K = range(4)
PAIRS = tuple(combinations(K, 2))


def integer_table(raw, owner, lengths):
    check(
        set(owner) == set(K)
        and raw.shape == (len(owner), 4)
        and np.isfinite(raw).all()
        and lengths.shape == (len(owner),)
        and lengths.dtype.kind in "iu"
        and (lengths > 0).all()
    )
    table = [
        [Fraction.from_float(float(v)) / int(n) for v in row]
        for row, n in zip(raw, lengths, strict=True)
    ]
    denominator = lcm(*(x.denominator for row in table for x in row))
    # Every simple cycle has at most four edges. This leaves room for strict ties.
    units = 4 * denominator
    data = [[x.numerator * (units // x.denominator) for x in row] for row in table]
    return units, data


def decisions(data, owner, offsets, rule):
    check(rule in ("favor", "first"))
    result = []
    for row, a in zip(data, owner, strict=True):
        values = [x + y for x, y in zip(row, offsets, strict=True)]
        best = max(values)
        result.append((values[a] == best) if rule == "favor" else (values.index(best) == a))
    return sum(map(int, result))


def groups(data, owner):
    return [[row for row, label in zip(data, owner, strict=True) if label == a] for a in K]


def gaps(data, owner, rule):
    block = groups(data, owner)
    check(rule in ("favor", "first"))
    return [
        [[s[a] - s[b] - int(rule == "first" and b < a) for s in block[a]] for b in K] for a in K
    ]


@dataclass(frozen=True)
class Edge:
    thresholds: list
    masks: list

    def eligible(self, d):
        return self.masks[bisect_left(self.thresholds, d)]


def edge(items):
    order = sorted(range(len(items)), key=items.__getitem__)
    masks = [0] * (len(order) + 1)
    for i in reversed(range(len(items))):
        masks[i] = masks[i + 1] | (1 << order[i])
    return Edge([items[i] for i in order], masks)


def tighten(z, a, b, d):
    # All pair bounds are closed on entry. A shorter path uses this new edge at most once.
    check(-z[b][a] <= d < z[a][b])
    tail = [d + z[b][j] for j in K]
    return [[min(z[i][j], z[i][a] + tail[j]) for j in K] for i in K]


def possible(edges, z, hi=False):
    masks = []
    for a in K:
        m = -1
        for b in K:
            if b != a:
                m &= edges[a][b].eligible(z[a][b] if hi else -z[b][a])
        masks.append(m)
    return masks


def best_branch(z, edges, points, alive):
    # Thresholds are exact integers. Partition [L,R] into [L,d] and [d+1,R].
    best = None
    for a, b in PAIRS:
        lo, hi = -z[b][a], z[a][b]
        if lo == hi:
            continue
        pa, pb = edges[a][b], edges[b][a]
        na = (alive[a] & ~pa.eligible(hi)).bit_count()
        nb = (alive[b] & ~pb.eligible(-lo)).bit_count()
        if na + nb == 0:
            continue
        u = points[a, b]
        left, right = bisect_left(u, lo), bisect_left(u, hi)
        check(left < right)
        mid = u[(left + right) // 2]
        order = (min(na, nb), na + nb, right - left, a, b, mid)
        if best is None or order > best:
            best = order
    if best is None:
        return None
    _, _, _, a, b, d = best
    return a, b, d


def solve(data, owner, rule):
    limit = gaps(data, owner, rule)
    edges = [[edge(row) for row in part] for part in limit]
    largest = max(abs(v) for part in limit for row in part for v in row)
    boundary = max(1, 3 * largest)
    points = {(a, b): sorted(set(limit[a][b]) | {-v - 1 for v in limit[b][a]}) for a, b in PAIRS}
    start = [[0 if a == b else boundary for b in K] for a in K]
    zero = [0] * 4
    chosen = zero
    optimum = decisions(data, owner, zero, rule)
    todo, visits, leaves = [start], 0, 0
    while todo:
        z = todo.pop()
        visits += 1
        alive = possible(edges, z)
        upper = sum(m.bit_count() for m in alive)
        if upper <= optimum:
            leaves += 1
            continue
        # Both anchored extrema are feasible. Rounding down their average preserves bounds.
        candidate = [(z[0][i] - z[i][0]) // 2 for i in K]
        value = sum(
            m.bit_count() for m in possible(edges, [[x - y for x in candidate] for y in candidate])
        )
        if value > optimum:
            chosen, optimum = candidate, value
        check(value <= upper)
        if upper == optimum:
            leaves += 1
            continue
        branch = best_branch(z, edges, points, alive)
        check(branch is not None, "undecided leaf")
        a, b, d = branch
        todo.extend([tighten(z, a, b, d), tighten(z, b, a, -d - 1)])
    check(visits + 1 == 2 * leaves and decisions(data, owner, chosen, rule) == optimum)
    return dict(correct=optimum, offsets=chosen, nodes=visits, leaves=leaves)


def perturbation(data, owner, target):
    """Minimum relaxed tolerance in units of four times the one-score error."""
    block = groups(data, owner)
    counts = tuple(map(len, block))
    sets = {}
    for a, b in PAIRS:
        x = sorted((s[a] - s[b] for s in block[a]), reverse=True)
        y = sorted(s[a] - s[b] for s in block[b])
        sets[a, b] = x, y

    def count(delta):
        tests = {}
        for (a, b), (x, y) in sets.items():
            f = [len(y), *(bisect_right(y, v + delta) for v in x)]
            tests[a, b] = Comparison(np.empty(0), np.array(f))
        return ceiling(counts, tests)

    # The relaxed capacity changes only at these nonnegative pair gaps.
    grid = sorted({0} | {u - v for x, y in sets.values() for u in y for v in x if u > v})
    lo, hi = -1, len(grid) - 1
    check(count(grid[hi]) >= target)
    while hi - lo > 1:
        m = (lo + hi) // 2
        if count(grid[m]) >= target:
            hi = m
        else:
            lo = m
    delta = grid[hi]
    return dict(
        floor=count(0),
        four_epsilon=delta,
        below=count(delta - 1) if delta else 0,
        at=count(delta),
    )
