"""An exact screening pass for a bounded comparison field with shared anchors."""

from dataclasses import dataclass

import numpy as np

from .revision import Verdict


def through(paths, score):
    """Best value of a compatible triple forced through each vertex."""
    a, b, c = score
    left = np.where(paths.left, a[:, None], -np.inf).max(0)
    right = np.where(paths.right, c[None, :], -np.inf).max(1)
    first = a + np.where(paths.left, (b + right)[None, :], -np.inf).max(1)
    last = c + np.where(paths.right, (b + left)[:, None], -np.inf).max(0)
    return first, left + b + right, last


def distance(graph, lead):
    """L1 distance of every influence row to one row, for unit edge weights."""
    k = len(graph.anchors)
    n = graph.n
    is_anchor = np.zeros(n, bool)
    is_anchor[graph.anchors] = True
    # Edges of the anchor clique, the direct edge, and the remaining three
    # types of anchor-to-leaf edges, grouped by coincidence of endpoints.
    m = n - k
    mix = (k - 1) / n + (k + n - 1 + 2 * (k - 1) * (m - 1) + (k - 1) * (n - 1)) / (n * k)
    if is_anchor[lead]:
        out = np.where(is_anchor, 2.0 - 2.0 / n, mix)
    else:
        out = np.where(is_anchor, mix, 2.0)
    out[lead] = 0.0
    return out


def affected(graph, live):
    """A sufficient set. For unit weights remove common shifts symbolically."""
    if live.sum() == 1:
        return np.zeros(graph.m, bool)
    anchors = np.zeros(graph.n, bool)
    anchors[graph.anchors] = True
    if np.all(anchors[live]) or not np.any(anchors[live]):
        return live[graph.i] | live[graph.j]
    return ~anchors[graph.j] | live[graph.i] | live[graph.j]


@dataclass
class Screen:
    graphs: list
    live: list
    required: list


def sufficient(states, paths, base, weights, factor, radii, eps=1.0e-10):
    if (
        len(radii) != 3
        or len(weights) != 3
        or len(states) != 3
        or not np.isfinite([*radii, *weights, factor, eps]).all()
        or min(radii) < 0
        or min(weights) <= 0
        or eps < 0
    ):
        raise ValueError("Check scalar bounds, weights and phases")
    graphs = [z.graph(factor) for z in states]
    score = [s * w for s, w in zip(base, weights, strict=True)]
    p = paths.best(score)
    terms = []
    for j, g in enumerate(graphs):
        v = score[j]
        if factor == 0.0:
            diameter = distance(g, p[j])
        else:
            t = g.influence()
            diameter = np.sum(np.abs(t - t[p[j]]), axis=1)
        terms.append(v - v[p[j]] + weights[j] * radii[j] * diameter)
    live = [z >= -eps for z in through(paths, terms)]
    masks = []
    for j, (g, ok) in enumerate(zip(graphs, live, strict=True)):
        if not ok[p[j]]:
            raise ArithmeticError("Lost incumbent")
        if ok.sum() == 1 or radii[j] == 0:
            needed = np.zeros(g.m, bool)
        elif factor == 0.0:
            needed = affected(g, ok)
        else:
            # Positive nonuniform weights generally couple the anchor
            # rankings. Leave all comparisons of any unresolved level in.
            needed = np.ones(g.m, bool)
        masks.append(needed)
    return Screen(graphs, live, masks)


def screen(states, paths, base, weights, factor, radii, oracle, eps=1.0e-10):
    law = sufficient(states, paths, base, weights, factor, radii, eps)
    m = law.required
    corrected = [np.zeros(g.m) for g in law.graphs]
    steps = 0

    def acquire(which):
        nonlocal steps
        if not any(mask.any() for mask in which):
            return
        steps += 1
        for j, g in enumerate(law.graphs):
            indices = np.flatnonzero(which[j])
            if not len(indices):
                continue
            d = np.asarray(oracle(j, indices), float)
            if d.shape != indices.shape or not np.isfinite(d).all():
                raise ValueError("Expected finite signed changes")
            r = radii[j]
            corrected[j][indices] = np.clip(d - g.changes(base[j])[indices], -r, r)

    def score():
        method = "uniform" if not factor else "reduced"
        return [
            w * (s + g.solve(delta, method)) if delta.any() else w * s
            for g, s, w, delta in zip(law.graphs, base, weights, corrected, strict=True)
        ]

    acquire(m)
    v = score()
    p = paths.best(v)
    # Force the exact full arithmetic order in a near tie.
    if any(not a.all() for a in m):
        gap = through(paths, v)
        runner = max(
            np.max(np.where(np.arange(len(z)) != k, z, -np.inf))
            for z, k in zip(gap, p, strict=True)
        )
        if paths.value(v, p) - runner <= eps:
            rest = [~a if r > 0 else np.zeros_like(a) for a, r in zip(m, radii, strict=True)]
            acquire(rest)
            m = [a | b for a, b in zip(m, rest, strict=True)]
            p = paths.best(score())
    return Verdict(p, m, corrected, steps, 0.0, 0.0, any(not a.all() for a in m))
