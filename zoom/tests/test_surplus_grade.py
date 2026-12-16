import numpy as np
import pytest
from scipy.optimize import linprog

from src.surplus_grade import frontier, minimum, normalizer, summary, tied


@pytest.mark.parametrize("seed", range(19))
def test_best_mixture_vs_independent_solver(seed):
    g = np.random.default_rng(seed)
    n, m = 11, 7
    z = g.integers(0, 51, (n, m)) / 50
    c = g.integers(1, 12, (n, m)).astype(float)
    t = c.min(1) + g.uniform(0, 11, n)
    score, i, j, share = frontier(c, z, t)
    for k in range(n):
        best = linprog(-z[k], c[k, None], [t[k]], np.ones((1, m)), [1.0])
        assert best.success
        assert np.isclose(-best.fun, score[k])
        a, b = i[k], j[k]
        assert c[k, a] * (1 - share[k]) + c[k, b] * share[k] <= t[k] + 1.0e-10
        assert z[k, a] * (1 - share[k]) + z[k, b] * share[k] == pytest.approx(score[k])


def test_inverse_cost():
    values = {
        k: dict(f1=np.array([v]), seconds=np.array([s]))
        for k, v, s in [("a", 0.2, 1.0), ("b", 0.45, 3.0), ("c", 0.8, 4.0)]
    }
    assert minimum(values, list(values), 0.4)["seconds"] == pytest.approx(2.0)
    assert tied(values, list(values), 2.0)["bound"] == pytest.approx(0.4)
    with pytest.raises(ValueError):
        tied(values, list(values), 0.5)


def test_decline_and_skip():
    y = np.array([[[0, 0.3, 0.2], [0.1, 0.2, 0.3], [0.4, 0.1, 0.3]]])
    show = np.array([[[0, 1, 2], [-1, 1, 2], [0, -1, 0]]])
    fee = np.ones((1, 3, 3, 3))
    fee[..., 0] = [1, 2, 4]
    r = summary(show, y, fee)
    assert r["f1"][0] == pytest.approx(0.3)
    assert r["available"][0] == pytest.approx(1 / 3)
    assert r["calls"][0] == pytest.approx(7 / 3)
    assert r["falls"][0] == pytest.approx(1 / 3)
    assert r["rises"][0] == pytest.approx(2 / 3)
    assert r["seconds"][0] == pytest.approx(6.0)


def test_books_as_groups():
    weights = np.arange(1, 20)
    g = np.repeat(np.arange(19), weights)
    avg = normalizer(g, 200)
    v = avg(g)
    sampled = np.random.default_rng(674382).integers(0, 19, (200, 19))
    ref = (weights[sampled] * sampled).sum(1) / weights[sampled].sum(1)
    np.testing.assert_allclose(v[1:], ref)
    assert np.isclose(v[0], g.mean())
