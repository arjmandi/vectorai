import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid, quad

from src.beacon_field import Benefit
from src.chime import EXACT, MODES, NOW, PRIOR, WEIGHT, blind, live, solve
from src.trail import Access
from tests.test_lantern_stage import example


def sample(seed, n=5):
    r = np.random.default_rng(seed)
    p = r.dirichlet(np.ones(8), n)
    w = p * r.uniform(0.01, 8, (n, 8))
    return r, p, Benefit(w, r.random(n) * 0.3)


def numeric(p, w, price, k, mode):
    """Time integral of independent future draws. No change of coordinates or line search."""
    time = np.linspace(0, 100, 65537)
    values = {0: np.zeros_like(time)}
    for mask in range(1, 1 << k):
        items = [j for j in range(k) if mask & (1 << j)]
        total = p[items].sum()
        if mode in (PRIOR, WEIGHT):
            items = [max(items, key=lambda a: (p if mode == PRIOR else w)[a])]
        gain = np.zeros_like(time)
        for j in items:
            future = values[mask ^ (1 << j)]
            stay = np.exp(-time * p[j]) * future
            mean = stay + cumulative_trapezoid(p[j] * stay, time, initial=0)
            reward = (1 - np.exp(-time * total)) * w[j] / total
            gain = np.maximum(gain, reward - price + mean)
        values[mask] = gain
    return time, values[(1 << k) - 1]


@pytest.mark.parametrize("seed", range(6))
def test_time_integral(seed):
    r, x, field = sample(132 + seed, n=1)
    x = x * 0.6 + 0.05
    price = r.uniform(0.02, 0.32)
    k = 3 + seed % 2
    for mode in (EXACT, WEIGHT, PRIOR):
        grid, ref = numeric(x[0], field.weights[0], price, k, mode)
        select = np.arange(0, len(grid), 137)
        n = len(select)
        p = x.repeat(n, 0)
        f = Benefit(field.weights.repeat(n, 0), np.zeros(n))
        s = np.full(n, (1 << k) - 1, np.uint8)
        actual = solve(p, f, [price], mode, remaining=s, time=grid[select])
        np.testing.assert_allclose(actual.value[0], ref[select], atol=2e-6, rtol=0)


@pytest.mark.parametrize("seed", range(16))
def test_two(seed):
    r, x, field = sample(seed, n=1)
    price = r.uniform(0.03, 0.35)
    p, w = x[0], field.weights[0]
    t = r.uniform(0.0, 12.0)
    candidates = [0]
    for j in range(2):
        k = 1 - j

        def payoff(s, item=k):
            return max(0, w[item] * (1 - np.exp(-p[item] * s)) / p[item] - price)

        expected = quad(lambda s, jj=j: p[jj] * np.exp(-p[jj] * s) * payoff(s), 0, t, epsabs=1e-11)[
            0
        ]
        expected += np.exp(-p[j] * t) * payoff(t)
        candidates.append(w[j] * (1 - np.exp(-p[:2].sum() * t)) / p[:2].sum() - price + expected)
    d = solve(x, field, [price], remaining=np.array([3], np.uint8), time=np.array([t]))
    np.testing.assert_allclose(d.value[0, 0], max(candidates), atol=1e-8, rtol=0)


@pytest.mark.parametrize("seed", range(17))
def test_derivative(seed):
    r, p, field = sample(seed, 8)
    fee = 0.12
    eps = 1e-6
    for force in (False, True):
        previous = None
        for mode in (EXACT, WEIGHT, PRIOR):
            z = solve(p, field, [0.0, fee - eps, fee, fee + eps, 10.0], mode, force)
            assert np.all(z.cells == (255 if mode == EXACT else 8))
            assert np.all(z.largest <= 256) and np.all(z.pieces <= 6561)
            assert np.all(z.lines <= 8 * 3**7)
            assert np.all(z.expected[:-1] + 1e-9 >= z.expected[1:])
            np.testing.assert_allclose(
                (z.value[1] - z.value[3]) / (2 * eps), z.expected[2], atol=1e-5, rtol=0
            )
            assert np.all(z.slope <= 0)
            if mode == EXACT:
                previous = z.value
                _, value, _ = blind(field, fee, force)
                assert np.all(previous[2] + 1e-10 >= value)
            else:
                assert np.all(previous + 1e-10 >= z.value)
            if force:
                assert np.all(z.first < 8)
            else:
                assert np.allclose(z.value[-1], field.fallback)
    t = r.random(8) * 9 + 1
    mass = p[:, :6].sum(1)
    times = np.exp(-t * mass)
    s = np.full(8, 63, np.uint8)
    base = solve(p, field, [fee], remaining=s, time=t)
    a, b = [
        solve(p, field, [fee], remaining=s, time=-np.log(times + u) / mass) for u in (-eps, eps)
    ]
    np.testing.assert_allclose((b.value - a.value) / (2 * eps) * mass, base.slope, atol=1e-5)


@pytest.mark.parametrize("seed", range(8))
def test_live(seed):
    y, raw, tables, est, ledger = example(95 + seed, 24)
    r, p, f = sample(894 + seed, 24)
    times = r.exponential(1 / p)
    for mode in MODES.values():
        for force in (False, True):
            reader = Access(raw)
            a = live(p, f, 0.2, mode, force, reader, lambda i, j, x: times[i, j])
            reader.match(a)
            masked = np.where(a.mask[:, None] & (1 << np.arange(8)), times, np.nan)
            b = solve(p, f, [0.2], mode, force, replay=masked)
            assert np.array_equal(a.mask, b.mask[0])
            assert np.array_equal(a.trace, b.trace[0])
            assert np.array_equal(a.billed, ledger.choose(a.mask)["tokens"])
            if mode != NOW:
                assert np.all(b.pieces > 0)


def test_ties_and_bad_arguments():
    p = np.full((1, 8), 1 / 8)
    f = Benefit(p.copy(), np.zeros(1))
    s = solve(p, f, [0, 0.02, 0.5], replay=np.ones_like(p))
    assert s.mask[0, 0] == 255 and s.first[0, 0] == 0
    assert s.first[2, 0] == 8
    for key in (0, -1, np.nan):
        with pytest.raises(ValueError):
            solve(p * key, f, [0.05])
    with pytest.raises(ValueError):
        solve(p, f, [0.02], replay=np.full_like(p, np.nan))
    with pytest.raises(ValueError):
        solve(p, f, [0.02], mode=4)
