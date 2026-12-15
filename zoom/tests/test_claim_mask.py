from itertools import product

import numpy as np
import pytest

from src.claim_mask import Requirements, gap_best


def sample(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(1, 11))
    p = g.integers(0, 19, n)
    q = g.integers(p, 19, n)
    c = g.integers(1, 9, n)
    h = np.array(list(product([False, True], repeat=n)))
    # All hidden paths in integer arithmetic. Sum the weights of subsets of every display.
    r = np.where(np.column_stack([np.zeros(len(h), bool), h[:, :-1]]), q, p)
    a = np.where(h, r, 19 - r).prod(axis=1)
    assert a.sum() == 19**n
    for i in range(n):
        a[h[:, i]] += a[~h[:, i]]
    return Requirements(p / 19, q / 19, c), h, a / (19**n), h @ c


@pytest.mark.parametrize("seed", range(240))
def test_best_and_all_prices(seed):
    model, h, u, spent = sample(seed)
    fees = np.arange(model.total + 1)
    ideal = np.zeros(len(fees))
    np.maximum.at(ideal, spent, u)
    ideal = np.maximum.accumulate(ideal)
    gap = gap_best(model.p, model.q, model.cost, fees)
    assert np.allclose(np.exp(gap.log_mass), ideal, rtol=2.0e-12, atol=0)
    np.testing.assert_allclose(gap.log_mass, model.evidence(gap.shown), atol=1e-12)
    assert np.allclose(np.exp(model.evidence(h)), u, rtol=1.0e-12, atol=0.0)
    for prune in (False, True):
        answer = model.best(fees, prune=prune)
        assert np.allclose(np.exp(answer.log_mass), ideal, rtol=2.0e-12, atol=0)
        assert np.all(answer.shown @ model.cost <= fees)
        np.testing.assert_allclose(answer.log_mass, model.evidence(answer.shown), atol=1e-12)
    curve = model.prices()
    assert np.all(curve.shown[:-1] <= curve.shown[1:])
    assert np.all(np.diff(curve.log_price) < 0)
    assert np.array_equal(curve.costs, curve.shown @ model.cost)
    prices = np.r_[0.0, np.exp(curve.log_price), np.geomspace(1e-9, 1, 7)]
    selected = np.stack([curve.open(v) for v in prices])
    ours = np.exp(model.evidence(selected)) - prices * (selected @ model.cost)
    reference = (u[:, None] - spent[:, None] * prices).max(0)
    np.testing.assert_allclose(ours, reference, atol=1e-14)


@pytest.mark.parametrize("seed", range(93))
def test_locked_both_ways(seed):
    model, h, u, spent = sample(seed)
    caps = np.unique([1, 5, 11, 15, 32, model.total])
    for reverse in [True, False]:
        out = model.nested(caps, reverse=reverse)
        assert np.all(out.shown[:-1] <= out.shown[1:])
        assert np.all(out.shown @ model.cost <= caps)
        mask = np.ones(len(u), bool)
        for i in np.argsort(-caps if reverse else caps):
            allowed = mask & (spent <= caps[i])
            assert u[allowed].max() == pytest.approx(np.exp(out.log_mass[i]), abs=1e-14)
            mask &= np.all(h <= out.shown[i] if reverse else h >= out.shown[i], axis=1)
    g = np.random.default_rng(seed)
    lock = g.integers(-1, 2, model.n)
    fixed = (h[:, lock != 0] == (lock[lock != 0] > 0)).all(axis=1)
    k = spent[fixed].min()
    if k > 0:
        with pytest.raises(ValueError):
            model.best([k - 1], lock)
    out = model.best([k, model.total], lock)
    gap = gap_best(model.p, model.q, model.cost, [k, model.total], lock)
    np.testing.assert_allclose(gap.log_mass, out.log_mass, atol=1e-12)
    np.testing.assert_allclose(gap.log_mass, model.evidence(gap.shown), atol=1e-12)
    assert np.all(out.shown[:, lock != 0] == (lock[lock != 0] > 0))
    assert np.exp(out.log_mass[0]) == pytest.approx(u[fixed & (spent <= k)].max(), abs=1e-14)
    assert np.exp(out.log_mass[1]) == pytest.approx(u[fixed].max(), abs=1e-14)


@pytest.mark.parametrize("seed", range(48))
def test_stressed_dominance(seed):
    g = np.random.default_rng(seed)
    n = 391
    p = 10 ** g.uniform(-11, -0.01, n)
    q = 1 - (1 - p) * 10 ** g.uniform(-7, -0.02, n)
    q[::25] = p[::25]
    c = g.integers(1, 7, n)
    model = Requirements(p, q, c)
    fees = [0, 5, 12, 23, 75, 170]
    fast = model.best(fees)
    slow = model.best(fees, prune=False)
    assert fast.peak < slow.peak
    assert fast.visits < slow.visits
    np.testing.assert_allclose(fast.log_mass, slow.log_mass, atol=1e-9)
    np.testing.assert_allclose(fast.log_mass, model.evidence(fast.shown), atol=1e-8)


def test_underflow_and_validation():
    n = 4096
    m = Requirements(np.full(n, 0.8), np.full(n, 0.8), np.ones(n, int))
    a = m.best([0, 24])
    assert np.isfinite(a.log_mass).all() and (np.exp(a.log_mass) == 0).all()
    np.testing.assert_allclose(a.log_mass, np.log(0.2) * np.array([n, n - 24]), atol=1e-7)
    for p, q, w in [
        ([1.0], [1.0], [1]),
        ([0.6], [0.5], [1]),
        ([-1.0], [0.2], [1]),
        ([0.2], [0.5], [0]),
        ([0], [0], [1.2]),
    ]:
        with pytest.raises(ValueError):
            Requirements(p, q, w)
    with pytest.raises(ValueError):
        m.best([-1])
    with pytest.raises(ValueError):
        m.best([2], np.ones(2, int))
    with pytest.raises(ValueError):
        m.nested([2, 1])
    with pytest.raises(ValueError):
        m.evidence([True])
