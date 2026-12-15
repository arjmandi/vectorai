from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from src.edit_graph import Comparison, Paths
from src.edit_screen import affected, distance, screen, sufficient, through
from src.revision import changes, price


@pytest.mark.parametrize("n", range(1, 21))
def test_exact_diameter(n):
    rng = np.random.default_rng(9987 + n)
    for k in range(1, n + 1):
        ids = rng.choice(n, k, replace=False)
        graph = Comparison.make(n, ids)
        h = graph.influence()
        for i in range(n):
            np.testing.assert_allclose(distance(graph, i), np.abs(h - h[i]).sum(1), atol=1.0e-12)
            live = rng.random(n) < rng.random()
            live[i] = True
            relevant = affected(graph, live)
            np.testing.assert_allclose((h - h[i])[live][:, ~relevant], 0.0, atol=1.0e-12)


@pytest.mark.parametrize("seed", range(150))
def test_single_screen(seed):
    rng = np.random.default_rng(seed)
    states = []
    values = []
    base = []
    masks = []
    for j in range(3):
        n = int(rng.integers(1, 13))
        anchors = rng.choice(n, min(5, n), replace=False)
        g = Comparison.make(n, anchors)
        weights = rng.random(g.m)
        states.append(
            SimpleNamespace(
                graph=lambda f, g=g, weights=weights: Comparison.make(
                    g.n, g.anchors, 1.0 + f * weights
                )
            )
        )
        x = rng.normal(size=n)
        d = g.changes(x) + 0.4 * rng.normal(size=g.m)
        if seed % 3 == 0:
            x = x.round()
            d = d.round()
        base.append(x)
        values.append(d)
        mask = rng.random((n, 7)) < 0.5
        mask[0] = np.arange(7) < j + 1
        masks.append(mask)
    paths = Paths.from_indicators(masks)
    through_value = through(paths, base)
    specific = [np.full(len(a), -np.inf) for a in base]
    for h in product(*(range(v) for v in paths.size)):
        if paths.left[h[0], h[1]] and paths.right[h[1], h[2]]:
            quality = paths.value(base, h)
            for j, k in enumerate(h):
                specific[j][k] = max(specific[j][k], quality)
    for a, b in zip(specific, through_value, strict=True):
        np.testing.assert_allclose(a, b, atol=1.0e-14)
    w = (1.0, 1.4, 0.75)
    radii = (0.5 * (seed % 4), 0.12, 0.3)
    for factor in (0.0, 6.0):
        ref = changes(states, base, values, radii, factor)
        solution = price(paths, ref, w)
        keep = sufficient(states, paths, base, w, factor, radii)
        assert all(m[h] for m, h in zip(keep.live, solution, strict=True))
        called = [set() for _ in range(3)]

        def reveal(j, sel, called=called):
            assert not called[j].intersection(sel)
            called[j].update(sel.tolist())
            return values[j][sel]

        verdict = screen(states, paths, base, w, factor, radii, reveal)
        assert verdict.winner == solution and verdict.steps <= 2
        for obs, paid in zip(called, verdict.paid, strict=True):
            assert obs == set(np.flatnonzero(paid))
