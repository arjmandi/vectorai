from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from src.hinge import crossing, penalties, single_signal
from src.marker_buy import Windows
from src.marker_channel import channel


def brute(p, views, full):
    if full:
        return np.prod(np.where(views, 1, 1 - p), axis=1).max()
    return (views @ p).max()


def observed(p, ready, i, complete, signals):
    start = brute(p, ready, complete)
    gain = 0.0
    for yes, weight in zip(signals.true[i], signals.mass[i], strict=True):
        if weight > 0:
            b = p.copy()
            b[i] = yes / weight
            gain += weight * brute(b, ready, complete)
    return gain - start


@pytest.mark.parametrize("seed", range(118))
@pytest.mark.parametrize("complete", [True, False])
def test_information(seed, complete):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 9))
    k = int(rng.integers(1, 7))
    costs = rng.integers(1, 14, n)
    caps = [0, 5, 11, 26, int(costs.sum())]
    p = rng.choice([0, 1, 0.5, 1.0e-14, 0.99999999999, *rng.uniform(size=8)], size=n)
    yes = rng.dirichlet(np.ones(k), size=n)
    no = rng.dirichlet(np.ones(k), size=n)
    if seed % 10 == 0:
        no = yes.copy()
    signals = channel(p, yes, no)
    perfect = channel(p, np.tile([0, 1], (n, 1)), np.tile([1, 0], (n, 1)))
    views = np.array(list(product([0, 1], repeat=n)), bool)
    sides = penalties(p, costs, caps, complete)
    c = crossing(p, costs, caps, complete)
    gain, limit = c.value(signals)
    assert (gain >= 0).all() and (limit >= 0).all()
    assert np.isfinite(gain + limit).all()
    np.testing.assert_allclose(c.value(perfect)[0], limit, atol=2e-14)
    for t, b in enumerate(caps):
        allowed = views[views @ costs <= b]
        for j in range(n):
            injury = p.copy()
            injury[j] = 0.0
            for use in (0, 1):
                group = allowed[allowed[:, j] == use]
                if not len(group):
                    assert sides[j, t, use] == np.inf
                    continue
                true = brute(injury, group, complete)
                val = np.exp(-sides[j, t, use]) if complete else injury.sum() - sides[j, t, use]
                assert abs(val - true) < 1e-13
            assert abs(observed(p, allowed, j, complete, signals) - gain[j, t]) < 1.0e-12
            assert abs(observed(p, allowed, j, complete, perfect) - limit[j, t]) < 1.0e-12


def panel(g):
    k = int(g.integers(1, 5))
    cost = g.integers(1, 5, k)
    values = []
    counts = []
    left = []
    right = []
    offset = 0
    for i, c in enumerate(cost):
        for _ in range(int(g.integers(1, 6))):
            a = g.integers(c)
            b = g.integers(a + 1, c + 1)
            values.append(g.integers(0, 8) / 8)
            counts.append(i)
            left.append(offset + a)
            right.append(offset + b)
        offset += c
    return SimpleNamespace(
        work=Windows(offset, left, right), cost=cost, claim=np.array(counts)
    ), np.array(values)


@pytest.mark.parametrize("seed", range(150))
def test_buy_one(seed):
    g = np.random.default_rng(seed)
    a, price = panel(g)
    cap = int(g.integers(0, a.work.n + 2))
    choices = [[-1, *np.flatnonzero(a.claim == k)] for k in range(len(a.cost))]
    best = 0.0
    for s in product(*choices):
        v = np.array(s)
        ids = v[v >= 0]
        if (a.work.hi[ids] - a.work.lo[ids]).sum() <= cap:
            best = max(best, price[ids].sum())
    pay, items = single_signal(a, price, cap)
    assert price[items].sum() == best
    assert pay.sum() <= cap and a.work.ready(pay)[items].all()
    assert len(np.unique(a.claim[items])) == items.sum()


@pytest.mark.parametrize("bad", [-1.0, 1.001, np.nan, np.inf])
def test_inputs(bad):
    with pytest.raises(ValueError):
        crossing([bad], [1], [2])
    with pytest.raises(ValueError):
        crossing([0.1], [bad], [2])
    with pytest.raises(ValueError):
        crossing([0.1], [1], [bad])


def test_purchase_fails_closed():
    a, price = panel(np.random.default_rng(16))
    for x, c in [(price, -1), (price[:-1], 1), (-price - 1, 2), (price * np.nan, 2)]:
        with pytest.raises(ValueError):
            single_signal(a, x, c)
    a.claim[0] = len(a.cost)
    with pytest.raises(ValueError):
        single_signal(a, price, 1)


def test_too_long_and_zero_mass():
    test = channel(
        np.array([0.7, 0.3]),
        np.array([[1.0, 0, 0], [1.0, 0, 0]]),
        np.array([[0.0, 0, 1], [0.0, 0, 1]]),
    )
    for full in (True, False):
        answer = crossing(test.prior, [4, 5], [1, 4, 8, 9], full)
        rise, peak = answer.value(test)
        np.testing.assert_allclose(peak, rise, atol=2.0e-16)
        np.testing.assert_allclose(peak[:, [0, 1, 3]], 0)
        assert np.all(peak[:, 2] > 0)
