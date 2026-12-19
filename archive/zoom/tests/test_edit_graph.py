from itertools import product

import numpy as np
import pytest

from src.edit_graph import Comparison, Paths, best_other, choose_anchors, indicator, worst_advantage


@pytest.mark.parametrize("seed", range(125))
def test_laplacian(seed):
    rng = np.random.default_rng(seed)
    n = 1 + int(rng.integers(30))
    z = rng.integers(0, 2, (n, 25)).astype(bool)
    anchors = choose_anchors(z, rng.normal(size=n), int(rng.integers(1, n + 1)))
    graph = Comparison.make(n, anchors)
    d = rng.normal(size=graph.m)
    ref = graph.solve(d, "direct")
    np.testing.assert_allclose(graph.solve(d, "uniform"), ref, atol=1.0e-12)
    np.testing.assert_allclose(graph.influence() @ d, ref, atol=1.0e-12)
    for g in (graph, Comparison.make(n, anchors, np.exp(rng.normal(size=graph.m)))):
        assert len(set(zip(g.i, g.j, strict=True))) == g.m
        assert np.all(g.i != g.j)
        s = g.solve(d)
        np.testing.assert_allclose(g.solve(d, "direct"), s, atol=1.0e-11)
        np.testing.assert_allclose(g.influence() @ d, s, atol=1.0e-11)
        np.testing.assert_allclose(g.matrix() @ s, g.divergence(d), atol=1.0e-11)
        drift = g.divergence(d - g.changes(s))
        np.testing.assert_allclose(drift, 0.0, atol=1.0e-11)
        assert abs(s.mean()) < 1.0e-10
        truth = rng.normal(size=n)
        np.testing.assert_allclose(g.solve(g.changes(truth)), truth - truth.mean(), atol=1.0e-11)
        x = g.changes(s)
        y = g.changes(truth)
        assert np.isclose(g.w @ ((y - d) ** 2), g.w @ ((y - x) ** 2) + g.energy(d, s))
        assert g.energy(d, s) <= g.energy(d, g.solve(d, "average")) + 1.0e-10
        np.testing.assert_allclose(g.trajectory(d, 0.0), 0.0, atol=1.0e-11)
        np.testing.assert_allclose(g.trajectory(d, 5000.0), s, atol=1.0e-10)
        before = g.trajectory(d, 0.1)
        after = g.trajectory(d, 0.1 + 1.0e-6)
        np.testing.assert_allclose(
            (after - before) / 1.0e-6, g.divergence(d - g.changes(before)), atol=1.0e-4, rtol=3.0e-4
        )


@pytest.mark.parametrize("seed", range(64))
def test_all_compatible_claims(seed):
    rng = np.random.default_rng(seed)
    states = []
    for j in range(3):
        x = rng.random((1 + seed % 5, 6)) < rng.random()
        x[0] = np.arange(6) < j
        states.append(x)
    g = Paths.from_indicators(states)
    pts = [
        p
        for p in product(*(range(n) for n in g.size))
        if all(np.all(~states[j][p[j]] | states[j + 1][p[j + 1]]) for j in (0, 1))
    ]
    assert g.count == len(pts)
    v = [rng.normal(size=n) for n in g.size]
    coef = [rng.normal(size=(n, 2)) for n in g.size]
    radii = [rng.random(2) for _ in v]
    leader = g.best(v)
    assert leader in pts
    assert np.isclose(g.value(v, leader), max(g.value(v, p) for p in pts))
    certified, challenge, terms = worst_advantage(g, v, coef, radii)
    other, p = best_other(g, terms, leader)
    assert challenge in pts
    assert p != leader
    worst = -np.inf
    alt = -np.inf
    for bits in product((-1, 1), repeat=6):
        scores = [v[j] + coef[j] @ (radii[j] * bits[2 * j : 2 * j + 2]) for j in range(3)]
        for q in pts:
            margin = g.value(scores, q) - g.value(scores, leader)
            worst = max(worst, margin)
            if q != leader:
                alt = max(alt, margin)
    assert np.isclose(certified, worst)
    assert np.isclose(alt, other)


def test_checks():
    assert indicator([[1], [0, 2]], 3).tolist() == [[False, True, False], [True, False, True]]
    for ids in ([], [1, 1], [2], [-1], [0.5]):
        with pytest.raises(ValueError):
            Comparison.make(2, ids)
    with pytest.raises(ValueError):
        Comparison.make(2, [1], [0])
    with pytest.raises(ValueError):
        Paths(np.eye(3, dtype=bool), np.zeros((3, 4), bool))
    with pytest.raises(ValueError):
        Comparison.make(3, [0, 1]).solve(np.array([np.nan, 1.0, 2.0]))
