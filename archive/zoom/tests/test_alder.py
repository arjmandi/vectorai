from itertools import product

import numpy as np
import pytest

from src.alder import calculate, quadrature, segment
from src.cedar import Rule, State, choose, experiment, normal
from src.native import extension


def generated(seed=13, n=7, m=25):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(n + 2) * 0.75, m)
    return State(np.ascontiguousarray(np.sort(p[:, : n + 1], axis=1)[:, ::-1]), p[:, -1].copy())


@pytest.mark.parametrize("cols", [1, 2, 3, 7, 9])
def test_sharp_bounds(cols):
    rng = np.random.default_rng(cols)
    for _ in range(75):
        v = np.sort(rng.random((64, cols)), axis=0)[::-1]
        z = v.mean(0)
        low, high = segment(z, v[0], v[-1], 1)
        actual = (1 - np.prod(1 - v, axis=1)).mean()
        assert low <= actual + 1e-12 and high >= actual - 1e-12
        if cols == 1:
            np.testing.assert_allclose([low, high], actual)
        middle = v[31]
        a, b = segment(v[:32].sum(0) / 64, v[0], middle, 0.5)
        c, d = segment(v[32:].sum(0) / 64, middle, v[-1], 0.5)
        assert low <= a + c + 1e-12 and high >= b + d - 1e-12
        e, f = segment(z, v[0], v[-1] * 0, np.inf)
        assert e <= low + 1e-12 and f >= high - 1e-12


@pytest.mark.parametrize("signal", [0.4, 1.0, 2.0, 3.0, 4.0])
@pytest.mark.parametrize("width", [1, 3, 8])
def test_certificates_nested(signal, width):
    rng = np.random.default_rng(515)
    for bins in (1, 2, 8, 128, 4096):
        x = generated(int(rng.integers(10000)), width, 9)
        r = Rule("batch", 1.0, signal, 0.91, 0.021)
        full = calculate("sort", x, r, bins)
        ordered = calculate("merge", x, r, bins).verify(r.price, full.low)
        np.testing.assert_allclose(ordered.low, full.low, atol=2e-13)
        prev = None
        for work in (0, 1, 7, 64):
            v = calculate("enclose", x, r, bins, work).verify(r.price, full.low)
            assert np.all(v.stats[:, 2] <= work)
            if prev is not None:
                assert np.all(v.high <= prev.high + 1e-12) and np.all(v.low >= prev.low - 1e-12)
            prev = v


@pytest.mark.parametrize("n", [1, 2, 5, 8])
@pytest.mark.parametrize("signal", [1.0, 3.0])
def test_continuous(n, signal):
    x = generated(n, n, 5)
    rule = Rule("step", 0.75, signal, 0.9, 0.008)
    result = calculate("enclose", x, rule, 0)
    expected = []
    for p, b in zip(x.pending, x.paid, strict=True):
        v, err = quadrature(p, b, signal, 0.9)
        assert abs(v[1] - normal(p[0], max(0.9 * p[1], b), signal)) < 2e-11
        expected.append(v)
    y = np.stack(expected)
    result.verify(rule.price, y, True)
    sel = ~result.unresolved
    assert np.array_equal(result.plan[sel], choose(y, rule.price)[sel])


def test_exact_ties_and_no_mass():
    x = State(
        np.array([[0.25, 0.25, 0.25, 0], [0.8, 0, 0, 0], [0.0, 0.0, 0.0, 0.0]]),
        np.array([0.25, 0.2, 1.0]),
    )
    r = Rule("batch", 1.0, 1.0, 1.0, 0.0)
    for m in (1, 8, 128):
        full = calculate("sort", x, r, m)
        for k in ("merge", "enclose"):
            a = calculate(k, x, r, m, 0).verify(0, full.low)
            assert a.plan[-1] == 0
            assert np.all(a.plan >= 0)
    z = calculate("enclose", x, r, 0, 0).verify(0, continuous=True)
    assert z.unresolved[-1] and z.plan[-1] == -1


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_exact_enumeration(n):
    x = generated(11, n, 3)
    r = Rule("batch", 1.0, 2.0, 0.975, 0.05)
    q = experiment(r.signal, 4)[0]
    ratio = q[::-1] / q
    full = calculate("merge", x, r, 4)
    for a, (p, b) in enumerate(zip(x.pending, x.paid, strict=True)):
        for k in range(n + 1):
            val = 0.0
            for undo in product(range(4), repeat=k):
                ix = list(undo)
                best = max(b, p[k] * r.credit, max(p[:k] * ratio[ix], default=0))
                val += q[ix].prod() * best
            assert abs(val - full.low[a, k]) < 2e-13


def test_bad_inputs():
    y = extension("alder").run
    p = np.array([[0.4, 0.3, 0.2]])
    outside = np.array([0.1])
    q = experiment(1.0, 8)[0]
    for v in (p * 2, p[:, ::-1].copy(), p * -1, np.full_like(p, np.inf)):
        with pytest.raises(ValueError):
            y(v, outside, q, 1.0, 0.9, 0.05, 30, False)
    with pytest.raises(ValueError):
        y(p, outside, q[::-1].copy(), 1.0, 0.9, 0.05, 30, True)
    with pytest.raises(ValueError):
        y(p, outside, np.array([]), 1.0, 0.9, 0.05, 30, True)
    with pytest.raises(ValueError):
        y(p, outside, q, 1.0, 0.9, 0.05, 3000, False)
