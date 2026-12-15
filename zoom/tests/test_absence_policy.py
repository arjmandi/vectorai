import numpy as np
import pytest

from src.absence_mixture import envelope
from src.absence_policy import KNOTS, NO, boundary, depth, forecast, masses, project, tariff


@pytest.mark.parametrize("seed", range(140))
def test_law(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 46
    p = project(rng.uniform(-2, 2, n))
    val = rng.uniform(-2, 2, n)
    assert np.allclose(project(val) @ KNOTS, val)
    first = np.column_stack([rng.uniform(-1, 1, (n, 3)), p + rng.normal(0, 0.1, p.shape)])
    weights = masses(first[:, 3:])
    for method in ("option", "raw"):
        loc = forecast(first, method)
        a, c = first[:, :2].T
        axis = KNOTS if method == "raw" else KNOTS[None] + (c - a - weights @ KNOTS)[:, None]
        assert np.allclose(a + (weights * np.maximum(0, axis - loc[:, None])).sum(1) - loc, 0.0)
        if method == "option":
            assert np.all(loc >= np.maximum(a, c / 2) - 1e-10)
    with pytest.raises(ValueError):
        boundary(np.ones(1), [[1.0]], np.array([[3.0, 2.0]]))


@pytest.mark.parametrize("seed", range(120))
def test_prices(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 15
    a, b = rng.integers(-5, 5, (2, n))
    costs = rng.integers(1, 45, n)
    for budget in (400, 500, 875, 1000):
        cut, paid, total = tariff(a, b, costs, budget)
        choices = [int((costs * depth(a, b, k)).sum()) for k in (*a, *b, -NO)]
        assert paid == max(t for t in choices if t * 1000 <= budget * total)
        assert paid == int((costs * depth(a, b, cut)).sum())
    x = np.full(n, NO)
    with pytest.raises(ValueError):
        tariff(x, b, costs, 500)
    cut, paid, total = tariff(x, b, costs, 750)
    assert np.all(depth(x, b, cut) >= 2)
    cut, paid, total = tariff(a, x, costs, 750)
    assert np.all(depth(a, x, cut) != 2)


@pytest.mark.parametrize("seed", range(120))
def test_mix(seed):
    rng = np.random.default_rng(seed)
    hits = rng.integers(0, 20, (5, 4))
    offered = hits + rng.integers(0, 20, (5, 4))
    truth = rng.integers(21, 51, 5)
    prices = np.array([4, 8, 8, 12])
    allowance = rng.integers(4, 13, 5)
    for exact in (True, False):
        best, i, j, u = envelope(hits, offered, truth, prices, allowance, exact)
        rows = np.arange(5)
        v = (1 - u) * prices[i] + u * prices[j]
        assert np.all(v <= allowance + 1.0e-9)
        if exact:
            assert np.allclose(v, allowance)
        score = (
            2
            * ((1 - u) * hits[rows, i] + u * hits[rows, j])
            / (truth + (1 - u) * offered[rows, i] + u * offered[rows, j])
        )
        assert np.allclose(score, best)
        for x in range(4):
            for y in range(x, 4):
                z = np.arange(9) / 8.0
                costs = (1 - z) * prices[x] + z * prices[y]
                correct = hits[:, x, None] * (1 - z) + hits[:, y, None] * z
                expected = offered[:, x, None] * (1 - z) + offered[:, y, None] * z
                f = 2 * correct / (truth[:, None] + expected)
                legal = costs == allowance[:, None] if exact else costs <= allowance[:, None]
                assert np.all((best[:, None] >= f - 1.0e-9) | (~legal))


def test_nonadditive():
    # The mixture pools counts instead of averaging the two endpoint F1s.
    best, *_ = envelope(np.array([2, 10]), np.array([2, 10]), 10, np.array([4, 12]), 8, True)
    assert float(best) == pytest.approx(12 / 16)
