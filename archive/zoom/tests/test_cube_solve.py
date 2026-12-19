from itertools import product

import numpy as np
import pytest

from src.cube_budget import allocate, first, upgrades
from src.cube_solve import (
    ADD,
    ARC,
    ORDER,
    D,
    R,
    U,
    centered,
    certificate,
    differences,
    integrate,
    walk,
)


@pytest.mark.parametrize("seed", range(40))
def test_exact_batch(seed):
    rng = np.random.default_rng(seed)
    n = 4
    m = 5
    prices = rng.integers(8, size=(n, m))
    fees = rng.integers(-20, 20, size=(n, m))
    allow = rng.random(size=(n, m)) < 0.6
    allow[:, 0] = True
    combos = np.array(list(product(range(m), repeat=n)))
    rows = np.arange(n)
    bills = prices[rows, combos].sum(axis=1)
    gains = fees[rows, combos].sum(axis=1)
    valid = allow[rows, combos].all(axis=1)
    for cap in (0, 3, 10, 15, 20, 30):
        z = allocate(prices, fees, cap, allow)
        viable = valid & (bills <= max(cap, min(bills[valid])))
        top = max(gains[viable])
        assert z.utility == top
        assert z.paid == min(bills[viable & (gains == top)])
        target = top - 7
        a = allocate(prices, fees, cap, allow, target)
        assert a.paid == min(bills[viable & (gains >= target)])
        with pytest.raises(ValueError):
            allocate(prices, fees, cap, allow, top + 0.1)


def test_second():
    cost = np.tile(100 + ORDER * 50, (7, 1))
    value = np.tile((ORDER - 1) * 2.0, (len(cost), 1))
    base = first(cost, value, 35)
    assert base.paid == base.floor == 1050
    assert (ORDER[base.index] == 1).all()
    v = upgrades(cost, base, value, 60)
    change = v.index != base.index
    assert (v.index & base.index == base.index).all()
    assert v.paid == cost[np.arange(7), v.index][change].sum() == 200
    assert v.utility == 2
    z = upgrades(cost, base, value, 100, np.arange(7) < 2)
    assert list(z.index[:2]) == [15, 15]
    assert z.paid == 600
    for bad in (-1, 101):
        with pytest.raises(ValueError):
            first(cost, value, bad)


def test_incidence():
    assert len(ARC) == 32 and len(ADD) == 50
    assert np.array_equal(U.T @ U, np.eye(16))
    assert np.array_equal(U @ np.diag(2 * ORDER) @ U.T, D.T @ D)
    inverse = np.linalg.pinv(D.T @ D)
    for s, t in product(range(16), repeat=2):
        r = inverse[s, s] + inverse[t, t] - 2 * inverse[s, t]
        assert abs(R[(s ^ t).bit_count()] - r) < 1e-13


@pytest.mark.parametrize("seed", range(50))
def test_projection(seed):
    rng = np.random.default_rng(seed)
    target = rng.random((7, 16))
    assert differences(target).shape == (7, 50)
    for rev in (False, True):
        assert np.allclose(walk(target @ D.T, rev), target - target[:, :1])
    g = rng.normal(size=(7, 32))
    assert np.allclose(centered(integrate(g)), (np.linalg.lstsq(D, g.T, rcond=None)[0]).T)
    cert = certificate(g, target)
    assert np.all(cert["worst_gap"] <= cert["limit"] + 1e-12)
    for answers in (
        [integrate(g, degree=k) for k in range(5)],
        [integrate(g, time=t) for t in (0, 0.1, 0.2, 0.5, 1.0, 8.0, np.inf)],
    ):
        gaps = [((a @ D.T - g) ** 2).sum(axis=1) for a in answers]
        assert (np.diff(gaps, axis=0) <= 1e-10).all()
        assert (answers[0] == 0).all()


def test_refuse_bad_inputs():
    for a in (np.zeros(31), np.full(32, np.inf)):
        with pytest.raises(ValueError):
            integrate(a)
    for t in (-1.0, np.nan):
        with pytest.raises(ValueError):
            integrate(np.zeros(32), time=t)
    with pytest.raises(ValueError):
        allocate([[1]], [[2]], 4, [[False]])
