"""Exact preference-shift certificates. Diagnostics only, using the reference labels."""

from dataclasses import dataclass
from itertools import permutations

import numpy as np

from .guten import check

CLASSES = (0, 1, 2)
CYCLES = ((0, 1), (0, 2), (1, 2), (0, 1, 2), (0, 2, 1))


def integer(values):
    z = np.asarray(values)
    check(z.ndim == 2 and z.shape[1] == 3 and z.dtype.kind in "fiu" and np.isfinite(z).all())
    ratios = [float(x).as_integer_ratio() for x in z.flat]
    scale = max((s for _, s in ratios), default=1)
    data = [p * (scale // s) for p, s in ratios]
    return [tuple(data[i : i + 3]) for i in range(0, len(data), 3)], scale


@dataclass(frozen=True)
class Certificate:
    valid: bool
    same: bool
    sign: int
    cycle: int
    offset: tuple

    def feasible(self):
        return self.valid and self.sign > 0


def solve(scores, truth):
    """Bias coordinates have denominator six in units of a common exact dyadic scale."""
    check(len(scores) > 0 and len(scores) == len(truth))
    if -1 in truth:
        return Certificate(False, False, 0, 0, ())
    edges = {}
    for s, y in zip(scores, truth, strict=True):
        check(y in CLASSES and len(s) == 3)
        for c in CLASSES:
            if c == y:
                continue
            v = s[y] - s[c]
            key = (y, c)
            if key not in edges or v < edges[key]:
                edges[key] = v
    costs = []
    for cycle in CYCLES:
        arcs = list(zip(cycle, cycle[1:] + cycle[:1], strict=True))
        if all(a in edges for a in arcs):
            costs.append((sum(edges[a] for a in arcs) * (6 // len(cycle)), len(cycle)))
    # With one target label there is no bound on a constructive strict margin.
    margin, order = min(costs) if costs else (6, 0)
    if margin <= 0:
        return Certificate(True, False, -int(margin < 0), order, ())
    offset = [0, 0, 0]
    for _ in range(2):
        for (u, v), value in edges.items():
            offset[v] = min(offset[v], offset[u] + 6 * value - margin)
    for s, y in zip(scores, truth, strict=True):
        check(all(6 * (s[y] - s[c]) + offset[y] - offset[c] >= margin for c in CLASSES if c != y))
    return Certificate(True, not costs, 1, 0, tuple(offset))


def permutation_check(scores, truth):
    check(len(truth) <= 4 and -1 not in truth)
    original = sum(z[t] for z, t in zip(scores, truth, strict=True))
    other = [
        sum(z[c] for z, c in zip(scores, q, strict=True))
        for q in set(permutations(truth))
        if q != tuple(truth)
    ]
    if not other:
        return 1
    v = original - max(other)
    return int(v > 0) - int(v < 0)


def response(first, second, a, b):
    check(a in CLASSES and b in CLASSES and a != b)
    delta = first[a] - first[b] - second[a] + second[b]
    return int(delta > 0) - int(delta < 0)
