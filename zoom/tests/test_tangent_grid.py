import numpy as np
import pytest
from scipy.special import softmax

from src.tangent import Memory, features, response
from src.tangent_grid import STEPS, aggregate, chart, select, solution


@pytest.mark.parametrize("scale", [0.01, 1.0, 10.0, 100.0, 1.0e4])
@pytest.mark.parametrize("n", STEPS)
def test_tv_and_values(n, scale):
    rng = np.random.default_rng(42)
    a = rng.exponential(scale, (13, 21))
    a -= a.min(axis=1, keepdims=True)
    b = rng.normal(size=21)
    out, bound = solution(a, b, n)
    truth = softmax(b - a, axis=1)
    assert np.max(0.5 * np.abs(out - truth).sum(axis=1) - bound) < 1e-12
    v = rng.normal(size=(21, 3))
    diameter = np.max(np.linalg.norm(v[:, None] - v[None, :], axis=2))
    assert np.max(np.linalg.norm((out - truth) @ v, axis=1) - diameter * bound) < 1e-11


@pytest.mark.parametrize("n", [1, 2, 4, 8, 16])
def test_direct_runge_kutta(n):
    rng = np.random.default_rng(1953)
    g = rng.uniform(size=(11, 9)) * 3
    b = rng.normal(size=9)
    w = np.exp(b)
    for _ in range(n):
        k1 = -g * w
        k2 = -g * (w + 0.5 * k1 / n)
        k3 = -g * (w + 0.5 * k2 / n)
        k4 = -g * (w + k3 / n)
        w = w + (k1 + 2 * k2 + 2 * k3 + k4) / (6 * n)
    expected = w / w.sum(1, keepdims=True)
    np.testing.assert_allclose(solution(g, b, n)[0], expected, atol=2e-15)


def test_select_fallback_and_work():
    b = np.array([[0.4, 0.15, 0.62, 0.65], [0.63, 0.98, 0.48, 0.7], [0.02, 0.04, 0.6, 0.81]])
    idx, n, trials, cost = select(b, 0.5, (1, 2, 4))
    np.testing.assert_array_equal(idx, [0, 0, 1, 3])
    np.testing.assert_array_equal(n, [1, 1, 2, 0])
    np.testing.assert_array_equal(trials, [1, 1, 2, 3])
    np.testing.assert_array_equal(cost, [0, 0, 1, 3])
    with pytest.raises(ValueError):
        select(b, 0, (1, 2, 4))
    with pytest.raises(ValueError):
        solution(b, np.zeros(4), 3)


def test_aggregates():
    rng = np.random.default_rng(53)
    q = rng.normal(size=(10, 4))
    m = Memory(rng.normal(size=(17, 4)), rng.normal(size=17), rng.normal(size=(17, 8)))
    p = features(q, m)[0]
    table = chart(q, m, p, response(q, m).y)
    for name, val in table.items():
        row = aggregate([val, val])
        assert row["solver"] == pytest.approx(row["source"])
        if name.startswith("bound"):
            assert row["max_bound"] <= float(name[5:])
        else:
            assert row["fallback"] == 0
