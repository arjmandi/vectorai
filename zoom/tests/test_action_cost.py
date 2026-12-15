import numpy as np
import pytest

from src.action_cost import BASE, changes, eligible, forecasts, indicators, route


def case(g):
    n = 20
    b = g.normal(size=(n, 8))
    a = g.normal(size=(n, 8, 6))
    a[:, :, :2] = [1, 4]
    q = g.integers(1, 64, n)
    d = g.integers(5, 400, (n, 8))
    return b, a, q, d


@pytest.mark.parametrize("seed", range(40))
def test_isolated_queries(seed):
    g = np.random.default_rng(seed)
    b, a, q, d = case(g)
    y = a.copy() if seed % 2 else None
    x, cost, winner, conf, order, v = indicators(b, a, q, d, y)
    assert np.isfinite(x).all()
    assert np.all(np.diff(v, axis=1) <= 0)
    assert (conf <= 5).all()
    assert np.all((winner >= 0) & (winner < 8))
    for i in [3, 5]:
        s = slice(i, i + 1)
        vals = indicators(b[s], a[s], q[s], d[s], None if y is None else y[s])
        for batch, one in zip((x, cost, winner, conf, order, v), vals, strict=True):
            np.testing.assert_allclose(batch[s], one)
    assert (cost[:, 0] == 0).all()
    for i, (w, rule) in enumerate(BASE):
        if i and rule.startswith("fixed") and w not in ("short", "careful"):
            length = min(384, int(w[1:]) if w != "full" else 384)
            seen = np.minimum(length, np.take_along_axis(d, order, 1)[:, : int(rule[-1])])
            tokens = np.minimum(384, seen + q[:, None] + 3)
            assert np.array_equal(cost[:, i], (tokens + 20).sum(1) + 16)


@pytest.mark.parametrize("seed", range(35))
def test_decisions(seed):
    g = np.random.default_rng(seed)
    cost = indicators(*case(g))[1]
    y = g.random((len(cost), len(BASE), 7))
    y[:, :, -1] = cost
    prediction = forecasts(changes(y, cost), cost)
    assert np.allclose(prediction[:, :, 2] * 175, cost)
    assert np.allclose(prediction[:, :, :2], y[:, :, 1:3] - y[:, :1, 1:3])
    for key in ("all", "direct", "no_skip", "full", "fixed"):
        ids = route(prediction, key, 0.1, 0.3)
        score = y[:, :, 1] + 0.1 * y[:, :, 2] - 0.3 * cost / 175
        score[:, ~eligible(key)] = -np.inf
        assert np.array_equal(ids, score.argmax(1))
    with pytest.raises(ValueError):
        route(prediction, "direct", 2, -0.5)


def test_lookup_limits():
    g = np.random.default_rng(864)
    p, a, q, d = case(g)
    a[0, 0, 1] = 1000
    with pytest.raises(ValueError):
        indicators(p, a, q, d)
    with pytest.raises(ValueError):
        eligible("future")
