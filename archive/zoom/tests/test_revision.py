from types import SimpleNamespace

import numpy as np
import pytest

from src.edit_graph import Comparison, Paths
from src.revision import adaptive, changes, grade, price


def case(seed):
    r = np.random.default_rng(seed)
    states = []
    values = []
    base = []
    mask = []
    for j in range(3):
        n = int(r.integers(1, 12))
        anchors = r.choice(n, min(4, n), replace=False)
        graph = Comparison.make(n, anchors)
        weights = r.random(graph.m)
        z = SimpleNamespace(
            graph=lambda f=0, graph=graph, weights=weights: Comparison.make(
                graph.n, graph.anchors, 1.0 + f * weights
            )
        )
        x = r.normal(size=n)
        d = graph.changes(x) + r.normal(size=graph.m)
        active = r.random((n, 7)) < 0.5
        active[0] = np.arange(7) < j + 1
        mask.append(active)
        if seed % 9 == 0:
            x = x.round()
            d = d.round()
        base.append(x)
        states.append(z)
        values.append(d)
    return states, Paths.from_indicators(mask), base, values


@pytest.mark.parametrize("seed", range(140))
def test_comparison_queries(seed):
    states, paths, base, measured = case(seed)
    w = (1.0, 1.4, 0.75)
    radii = (0.5 * (seed % 4), 0.12, 0.3)
    factor = 6.0 if seed % 2 else 0.0
    full = changes(states, base, measured, radii, factor)
    p = price(paths, full, w)
    fixed = [v * s for v, s in zip(w, full, strict=True)]
    for slack in (0.0, 0.1):
        called = [set() for _ in range(3)]

        def reveal(j, sel, called=called):
            assert not called[j].intersection(sel)
            called[j].update(sel.tolist())
            return measured[j][sel]

        result = adaptive(
            states, paths, base, w, factor, radii, reveal, batch=1 + seed % 9, slack=slack
        )
        if not slack:
            assert p == result.winner
        assert (
            paths.value(fixed, p) - paths.value(fixed, result.winner) <= result.residual + 1.0e-10
        )
        assert result.residual <= slack
        for obs, mask in zip(called, result.paid, strict=True):
            assert obs == set(np.flatnonzero(mask))
        for j, g in enumerate(states):
            out = grade(g, measured[j])
            np.testing.assert_allclose(
                out["limit"], g.graph().solve(measured[j], "direct"), atol=1.0e-10
            )
            np.testing.assert_allclose(
                out["weighted"], g.graph(6.0).solve(measured[j], "direct"), atol=1.0e-10
            )


def test_constant_bias():
    z, path, b, d = case(78)
    r = adaptive(z, path, b, (1.0, 1.0, 1.0), 0.0, [0.0] * 3, lambda *_: None)
    assert r.steps == 0 and not any(m.any() for m in r.paid)
    assert r.winner == path.best(b)
    with pytest.raises(ValueError):
        adaptive(z, path, b, (1.0, 1.0, 1.0), 0.0, [-1.0] * 3, lambda *_: None)
