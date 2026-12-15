from itertools import product

import numpy as np
import pytest

from src.absence_cap import BUDGETS, RULES, Allocation, extra, price_for, ranked, second_law


def inputs(n, seed):
    r = np.random.default_rng(seed)
    return (
        r.normal(size=(n, 18)),
        r.normal(size=(n, 2)),
        r.normal(size=n),
        r.normal(size=n),
        r.integers(1, 513, n),
    )


@pytest.mark.parametrize("seed", range(80))
def test_grid_inverse(seed):
    r = np.random.default_rng(seed)
    n = r.integers(1, 25)
    fees = r.integers(1, 50, n)
    thresholds = r.integers(-10, 11, n).astype(float)
    future = r.integers(-10, 11, (n, 4)).astype(float)
    p = r.multinomial(16, [0.25] * 4, n) / 16
    amount = int(r.integers(0, 2 * fees.sum() + 1))
    target = price_for(thresholds, future, p, fees, amount)

    def cost(t):
        return np.sum(fees * (thresholds > t) * (1 + (p * (future > t)).sum(1)))

    candidates = sorted(set([-np.inf, *thresholds, *future.ravel()]))
    assert target == next(t for t in candidates if cost(t) <= amount)
    assert cost(target) <= amount


@pytest.mark.parametrize("name,budget", list(product(RULES, BUDGETS)))
@pytest.mark.parametrize("n", [1, 2, 31, 512])
def test_never_overspend(name, budget, n):
    a = Allocation(name, budget, ratio=0.67, price=0.09)
    args = inputs(n, budget + n)
    lengths = args[-1]
    result = a.simulate(*args)
    assert np.min(result) >= 1 and np.max(result) <= 3
    assert int(result @ lengths) <= lengths.sum() * 3 * budget // 1000
    if n == 1 and budget < 667:
        assert result[0] == 1
    if name == "direct":
        assert not (result == 2).any()
    # Predictions of unpurchased states can be replaced without affecting any choice.
    unknown = args[1].copy()
    unknown[result == 1] = np.nan
    assert np.array_equal(a.simulate(args[0], unknown, *args[2:]), result)


@pytest.mark.parametrize("seed", range(20))
def test_forecast_mean(seed):
    first, *_ = inputs(121, seed)
    x, w = second_law(first)
    assert np.allclose((x * w).sum(1), first[:, 1].clip(-2, 2) - first[:, 0].clip(-2, 2))
    assert np.allclose(w.sum(1), 1)
    assert np.all(w >= 0)


def test_second_can_fit_shorter():
    assert ranked(np.array([2.0, 1.0, 0.0]), np.array([6, 7, 3]), 10).tolist() == [
        True,
        False,
        True,
    ]


def test_invalid():
    with pytest.raises(ValueError):
        extra(np.ones(7), 330)
    with pytest.raises(ValueError):
        Allocation("reserve", 501)
    with pytest.raises(ValueError):
        Allocation("risk", 500, ratio=1.1)
    with pytest.raises(ValueError):
        Allocation("risk", 500).simulate(*inputs(5, 42)[:-1], np.zeros(5, "i"))
