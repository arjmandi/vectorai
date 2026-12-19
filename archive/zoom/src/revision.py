"""Whole-quote readouts. Missing changes are not evaluated by the acquisition rule."""

from dataclasses import dataclass

import numpy as np

from .edit_graph import best_other, worst_advantage

CONTROLS = ("endpoints", "average", "similar_avg", "one")
PROJECTED = ("limit", "weighted")


def endpoints(graph, d):
    # A direct comparator rates each state against the same set of anchors,
    # including a zero self-comparison for anchors. It needs no linear solve.
    incoming = np.bincount(graph.j, d, minlength=graph.n)
    is_anchor = np.zeros(graph.n, bool)
    is_anchor[graph.anchors] = True
    other = is_anchor[graph.j]
    outgoing = np.bincount(graph.i[other], d[other], minlength=graph.n)
    return (incoming - outgoing) / len(graph.anchors)


def grade(z, d):
    g = z.graph()
    weighted = z.graph(6.0)
    return dict(
        endpoints=endpoints(g, d),
        average=g.solve(d, "average"),
        similar_avg=weighted.solve(d, "average"),
        one=g.solve(d, "step"),
        limit=g.solve(d, "uniform"),
        weighted=weighted.solve(d),
    )


def price(paths, levels, weights, free=False):
    return paths.best([x * w for x, w in zip(levels, weights, strict=True)], free)


def combine(a, b, fraction):
    return [(1.0 - fraction) * x + fraction * y for x, y in zip(a, b, strict=True)]


def changes(states, base, measured, radii, factor):
    out = []
    for z, b, d, r in zip(states, base, measured, radii, strict=True):
        g = z.graph(factor)
        e = np.clip(d - g.changes(b), -r, r)
        out.append(b + g.solve(e, "reduced" if factor else "uniform"))
    return out


@dataclass
class Verdict:
    winner: tuple
    paid: list
    observed: list
    steps: int
    advantage: float
    residual: float
    stopped: bool


def adaptive(states, paths, base, weights, factor, radii, oracle, batch=32, slack=0.0, eps=1.0e-10):
    """Ask oracle(level, edge_ids) only for the comparisons actually purchased."""
    if type(batch) is not int or batch < 1 or slack < 0 or eps < 0 or not np.isfinite(eps + slack):
        raise ValueError("Check batch and tolerance")
    n = 3
    if len(states) != n or len(base) != n:
        raise ValueError("Three levels are required")
    if len(weights) != n or any(w <= 0 or not np.isfinite(w) for w in weights):
        raise ValueError("Invalid purpose weights")
    graph = [z.graph(factor) for z in states]
    coefficients = [w * g.influence() for w, g in zip(weights, graph, strict=True)]
    m = [g.m for g in graph]
    if len(radii) != n:
        raise ValueError("Check radii")
    radius = [np.broadcast_to(v, (h,)).astype(float).copy() for v, h in zip(radii, m, strict=True)]
    if not all(np.isfinite(v).all() and (v >= 0).all() for v in radius):
        raise ValueError("Bad correction bounds")
    unexplored = [r.copy() for r in radius]
    measured = [np.zeros(h) for h in m]
    prior = [g.changes(x) for g, x in zip(graph, base, strict=True)]
    paid = [np.zeros(h, bool) for h in m]
    address = np.r_[0, np.cumsum(m)]
    steps = 0
    while True:
        provisional = [weights[j] * base[j] + coefficients[j] @ measured[j] for j in range(n)]
        winner = paths.best(provisional)
        # Recompute the full law in the same order at ties.
        if not any(mask.any() for mask in unexplored):
            final = [
                base[j] + g.solve(measured[j], "reduced" if factor else "uniform")
                for j, g in enumerate(graph)
            ]
            p = price(paths, final, weights)
            return Verdict(p, paid, measured, steps, 0.0, 0.0, False)
        bound, q, terms = worst_advantage(paths, provisional, coefficients, unexplored, winner)
        if q == winner:
            bound, q = best_other(paths, terms, winner)
        if bound < slack - eps or q is None:
            return Verdict(winner, paid, measured, steps, bound, max(0.0, bound), True)
        priority = np.concatenate(
            [
                np.abs(coefficients[j][winner[j]] - coefficients[j][q[j]]) * unexplored[j]
                for j in range(n)
            ]
        )
        # The largest uncanceled terms are the most a reader could learn
        # about this challenger. Fill a partial batch with the widest bounds.
        potential = np.concatenate(
            [np.ptp(coefficients[j], axis=0) * unexplored[j] for j in range(n)]
        )
        unknown = np.flatnonzero(np.concatenate(unexplored) > 0)
        order = np.lexsort((unknown, -potential[unknown], -priority[unknown]))
        choose = unknown[order[:batch]]
        steps += 1
        for j in range(n):
            sel = choose[(choose >= address[j]) & (choose < address[j + 1])] - address[j]
            if not len(sel):
                continue
            if paid[j][sel].any():
                raise RuntimeError("Repeat transaction")
            observed = np.asarray(oracle(j, sel), float)
            if observed.shape != sel.shape or not np.isfinite(observed).all():
                raise ValueError("Expected signed differences only at selected edges")
            r = radius[j][sel]
            measured[j][sel] = np.clip(observed - prior[j][sel], -r, r)
            paid[j][sel] = True
            unexplored[j][sel] = 0.0
