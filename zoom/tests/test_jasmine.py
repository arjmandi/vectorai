from fractions import Fraction

import numpy as np
import pytest

from src.jasmine import (
    Decoder,
    coord,
    extremes,
    initial,
    observations,
    odds,
    optimal,
    risk,
    witness,
)
from src.jasmine_verify import UNIT, D, bounds, bracket, power_peak, power_ratio, scaled, slope

FLOORS = (100, 10000, 10**8, 10**12)


@pytest.mark.parametrize("m", FLOORS)
@pytest.mark.parametrize("n", (0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64))
def test_best(m, n):
    a = 1 / m
    y, _ = optimal(a, n)
    at, h = extremes(a, y)
    nodes = [scaled(x) for x in np.exp(y)]
    intervals = bracket(m, nodes, [scaled(x) for x in np.exp(at)])
    lo, actual, hi = bounds(m, nodes, intervals)
    assert 0 < lo <= actual <= hi and hi / lo < 1.000000001
    assert np.isclose(hi / UNIT, h.max(), atol=0, rtol=1e-9)
    model = Decoder(a, np.exp(y))
    xs = np.geomspace(a, 1, 395)
    tests = odds(a, at)
    mat = observations(xs, np.r_[0.0, model.gates])
    exact = observations(xs, tests)
    out = model.coeff(tests) @ mat
    err = abs(exact - out)
    np.testing.assert_allclose(err[:, 0], h, atol=6e-13)
    np.testing.assert_allclose(err[:, -1], h, atol=6e-13)
    assert (err <= h[:, None] + 8e-13).all()
    q = model.coeff(np.r_[0.0, model.gates, np.inf])
    np.testing.assert_allclose(q, np.vstack([np.eye(n + 1), np.zeros(n + 1)]), atol=2e-14)
    x, b = witness(model, tests[n // 2])
    np.testing.assert_allclose(np.abs(b).sum(), 1)
    assert np.max(abs(model.store(x, b))) < 2e-11
    np.testing.assert_allclose(abs(observations(x, tests) @ b)[n // 2], h[n // 2], atol=2e-11)
    assert np.max(abs(model.bound(tests) - h)) < 1e-13


@pytest.mark.parametrize("m", FLOORS)
def test_power(m):
    for n in (0, 1, 2, 5, 16, 64, 1000000):
        v = bounds(m, [], power_peak(m, n), n)
        assert v[0] <= v[2]
        if n < 100:
            at, h = extremes(1 / m, initial(1 / m, n, "power"), True)
            np.testing.assert_allclose(h, v[2] / UNIT, atol=1e-80, rtol=1e-9)
    with pytest.raises(ArithmeticError):
        bounds(m, [], [(D // 2, D // 2 + 2)])
    with pytest.raises(ArithmeticError):
        bounds(m, [D // 2, D // 2], [(1, 5)] * 3)


@pytest.mark.parametrize("seed", range(16))
def test_round(seed):
    rng = np.random.default_rng(seed)
    num, den = sorted(rng.integers(1, 1000000000, 2).tolist())
    power = int(rng.integers(1, 490))
    lo = Fraction(*power_ratio(num, den, power, False))
    hi = Fraction(*power_ratio(num, den, power, True))
    assert lo <= Fraction(num, den) ** power <= hi
    nodes = sorted(rng.integers(15, 100, 5).tolist())
    nodes = [v * D // 101 for v in nodes]
    for i in range(1, 5):
        x = D * i // 7
        a, b = slope(100, nodes, x)
        v = Fraction(D**2, 100 * x * x - D**2) - Fraction(x * x, D**2 - x * x)
        v += sum(Fraction(x * t, x * x - t * t) for t in nodes)
        assert a <= v * 2**120 <= b


@pytest.mark.parametrize("method", ("visibility", "odds", "log", "chebyshev"))
def test_uneven(method):
    a = 0.0025
    y = initial(a, 5, method)
    model = Decoder(a, np.exp(y))
    t = np.geomspace(1e-10, 1e4, 71)
    u = coord(a, t)
    np.testing.assert_allclose(odds(a, u), t, rtol=1e-6)
    x = np.geomspace(a, 1, 257)
    delta = observations(x, t) - model.coeff(t) @ observations(x, np.r_[0.0, model.gates])
    assert np.max(np.abs(delta) - risk(a, u, y)[:, None]) < 5e-10


def test_invalid():
    for a, z in ((1, []), (-1, []), (0.1, [0.65, 0.65]), (0.5, [0.3]), (0.1, [1.0])):
        with pytest.raises(ValueError):
            Decoder(a, z)
    model = Decoder(0.25, [0.75])
    with pytest.raises(ValueError):
        model.coeff([-1])
    with pytest.raises(ValueError):
        model.store([0.01], [1.0])
