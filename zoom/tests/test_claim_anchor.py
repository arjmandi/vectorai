from itertools import product

import numpy as np
import pytest

from src.claim_anchor import curve, one, prices, solve
from src.claim_mask import Requirements


def laws(seed, n):
    g = np.random.default_rng(seed)
    p = g.uniform(1e-5, 0.9999, n)
    q = p + (1 - p) * g.uniform(0.0001, 0.9999, n)
    if seed % 3 == 0:
        q = p.copy()
    if seed % 5 == 1:
        p = g.choice([0.0, 0.05, 0.125, 0.5], n)
        q = np.maximum(p, g.choice([0.0, 0.125, 0.5, 0.75], n))
    if seed % 7 == 3:
        p[::2] = 0
        q[1::3] = p[1::3]
    if seed % 11 == 4:
        p = p * 1e-7
        q = p + 0.99999
    c = g.integers(1, 11, n)
    if seed % 4 == 0:
        c[:] = 1
    return Requirements(p, q, c)


def exact(law):
    z = np.array(list(product([False, True], repeat=law.n)))
    start = np.where(np.column_stack([np.zeros(len(z), bool), z[:, :-1]]), law.q, law.p)
    mass = np.prod(np.where(z, start, 1 - start), axis=1)
    assert np.isclose(mass.sum(), 1.0)
    # A display is complete iff it swallows the marked set. Sum all submasks.
    value = mass.copy()
    for i in range(law.n):
        block = value.reshape(-1, 2, 2**i)
        block[:, 1] += block[:, 0]
    return z, z @ law.cost, np.log(value)


@pytest.mark.parametrize("seed", range(140))
def test_all_prices_by_enumeration(seed):
    a = laws(seed, seed % 9 + 1)
    z, c, y = exact(a)
    r, w = solve(a)
    assert w.traversed >= a.n and w.log_bound == 0
    assert np.max(r) <= w.highest + 2e-12
    assert w.removed <= w.visits
    for log in (True, False):
        h = curve(a, r, log)
        assert np.all(np.diff(h.costs) > 0)
        assert np.all(np.diff(h.log_price) < 0)
        assert h.costs[0] == h.ends[0] == 0
        assert np.isclose(h.log_mass[-1], 0)
        assert np.array_equal(np.sort(h.order), np.arange(a.n))
        assert np.array_equal(h.display(h.costs) @ a.cost, h.costs)
        assert np.allclose(a.evidence(h.display(h.costs)), h.log_mass, rtol=1e-9, atol=2e-12)
        # Exact envelope can be higher only at one of the proposed line crossings or 0.
        switches = np.exp(h.log_price)
        tests = np.r_[0, switches, 1.005 * switches, 1.01 * w.highest]
        values = (y if log else np.exp(y))[:, None] - c[:, None] * tests
        new = (h.log_mass if log else np.exp(h.log_mass))[:, None] - h.costs[:, None] * tests
        assert np.max(abs(values.max(0) - new.max(0))) < 5e-10
        for t, score in zip(tests, values.max(0), strict=True):
            s = h.open(t)
            assert np.isclose(
                (a.evidence(s) if log else np.exp(a.evidence(s))) - t * (s @ a.cost),
                score,
                atol=2e-10,
            )
            if log:
                choice = one(a, t)
                assert a.evidence(choice) - t * (choice @ a.cost) == pytest.approx(score, abs=5e-10)
        state = h.at(0)
        for j in range(len(h.ends)):
            for u, v in [(0, j), (j, 0)]:
                state[h.change(u, v)] ^= True
                assert np.array_equal(state, h.at(v))


@pytest.mark.parametrize("seed", range(100))
def test_limited_depth(seed):
    a = laws(seed + 7, seed % 9 + 1)
    z, c, y = exact(a)
    for k in (0, 1, 2, 4, 8):
        r, w = solve(a, k)
        assert w.depth <= k
        assert w.visits <= k * a.n
        assert w.log_bound <= 0.25 * w.highest * 0.75**k * a.total + 1e-12
        for log in (False, True):
            h = curve(a, r, log)
            masks = h.display(h.costs)
            assert np.max(np.abs(a.evidence(masks) - h.log_mass)) < 1e-9
            points = np.r_[0, np.exp(h.log_price)]
            regret = np.max(
                (y if log else np.exp(y))[:, None] - c[:, None] * points, axis=0
            ) - np.max(
                (h.log_mass if log else np.exp(h.log_mass))[:, None] - h.costs[:, None] * points,
                axis=0,
            )
            assert np.min(regret) > -5e-9
            assert np.max(regret) <= (w.log_bound if log else w.bound) + 5e-9


@pytest.mark.parametrize("seed", range(60))
def test_hard_budget_reference(seed):
    a = laws(12 + seed, seed + 8)
    direct = a.prices()
    plan, s = prices(a)
    mask = plan.display(plan.costs)
    assert np.allclose(a.evidence(mask), plan.log_mass, rtol=1e-9, atol=1e-10)
    p = np.r_[0, np.exp(plan.log_price), np.exp(direct.log_price)]

    def f(x):
        return (np.exp(x.log_mass)[:, None] - x.costs[:, None] * p).max(axis=0)

    assert np.allclose(f(direct), f(plan), rtol=1e-10, atol=1e-11)
    # Root level is numbered zero. A terminal exact chord may itself require a solve.
    assert s.visits <= (s.depth + 1) * a.n


def test_overflow_and_zero():
    p = np.array([0.25, 0.25, 0.0, 0.0, 0.25])
    q = np.array([0.25, 0.25, 0.99, 0.1, 0.25])
    a = Requirements(p, q, [2_000_000_000] * 5)
    plan, _ = prices(a)
    assert plan.costs[-1] == a.total and plan.costs[-1] > 2**32
    z = Requirements(np.zeros(10), np.full(10, 0.2), np.ones(10, int))
    h, w = prices(z)
    assert len(h.costs) == 1 and w.calls == 0 and not h.open(0).any()
    assert not h.open(1).any()
    with pytest.raises(ValueError):
        one(a, -1)
    with pytest.raises(ValueError):
        prices(a, -2)
    with pytest.raises(ValueError):
        plan.open(np.nan)
    with pytest.raises(ValueError):
        plan.indices([-1])


def test_constant_income_and_log_underflow():
    p = np.full(8192, 0.15)
    a = Requirements(p, p, np.ones(len(p), int))
    h, w = prices(a)
    assert len(h.costs) == 2
    assert h.ends[-1] == a.n
    assert h.log_mass[0] < -1000 and np.isfinite(h.log_price).all()
    assert w.traversed < 5 * a.n
    assert not h.open(1.0).any()
    assert h.open(0.0).all()
