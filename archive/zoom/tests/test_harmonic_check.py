from itertools import product
from math import comb

import numpy as np
import pytest

from src.brush import gauss
from src.discount_curve import discounts
from src.harmonic import Prices
from src.harmonic_bound import Limited, conditional, envelope, majorant
from src.harmonic_check import Adaptive
from src.native import extension
from src.purchase_cert import conflicts, fill
from src.review_gradient import diagonal


@pytest.mark.parametrize("seed", range(30))
def test_discount_envelope_by_exhaustive_outcomes(seed):
    n = 2 + seed % 5
    k = 1 + seed % 5
    r = 1 + seed % 3
    d = np.r_[discounts(k), np.zeros(n + 1)]
    t, w = gauss(r)
    check = np.zeros((n + 1, n + 1))
    for h in range(n + 1):
        for u in range(n - h + 1):
            for v in range(h + 1):
                y = 0.0
                for states in product((False, True), repeat=u + v):
                    total = sum(states)
                    ti = 1 / (u + v + 1) / comb(u + v, total)
                    rule = (t**total * (1 - t) ** (u + v - total)) @ w
                    y += (ti - rule) * d[h + sum(states[:u]) - sum(states[u:])]
                check[h, u + v] = max(check[h, u + v], abs(y))
    actual = conditional(k, r, n)
    np.testing.assert_allclose(actual, check, rtol=0, atol=2e-15)
    f = majorant(actual)
    assert np.min(np.diff(f, axis=1)) >= 0
    assert np.min(np.diff(f, n=2, axis=1)) >= -1e-14
    assert np.all(f >= actual - 1e-15)


@pytest.mark.parametrize("seed", range(60))
def test_majorization_over_arbitrary_probabilities(seed):
    rng = np.random.default_rng(seed)
    m = int(rng.integers(3, 22))
    k = 1 + seed % 7
    n = m - 1
    r = 1 + seed % 4
    laws = rng.random(n) ** rng.uniform(0.1, 5.0)
    if seed % 4 == 0:
        laws[: n // 2] = 1.0
        laws[n // 2 :] = 0.0
    weights = np.ones(1)
    for p in laws:
        weights = np.convolve(weights, [1 - p, p])
    upper = conditional(k, r, n) @ weights
    extra = rng.random()
    index = min(256, int(np.ceil(256 * (laws.sum() + extra) / n)))
    for mode in ("count", "rank"):
        bound = envelope(m, k, r, 256, mode)
        assert np.all(bound[:-1, index] >= upper - 1e-14)
        assert np.all(bound[1:, index] >= upper - 1e-14)


@pytest.mark.parametrize("seed", range(65))
def test_interval_contains_every_integral(seed):
    rng = np.random.default_rng(81451 + seed)
    m = (3, 4, 7, 9, 10, 16, 24, 31, 32, 33, 64)[seed % 11]
    k = 1 + seed % 12
    a, b = rng.dirichlet(np.ones(6), 2)
    if seed % 3 == 0:
        a = np.array([0.5, 0.5, 0.0])
        b = np.array([0.0, 0.5, 0.5])
    elif seed % 3 == 1:
        a = np.array([0.5 - 1e-14, 0.5, 1e-14])
        b = np.array([0.5, 0.0, 0.5])
    p = rng.dirichlet(np.full(m + 1, 0.3), size=4)
    p[0] = 1 / (m + 1)
    p[1] = 0.0
    p[1, 0] = 1.0
    truth = Prices(m, a, b, k=k)(p)
    r = 1 + seed % min((m - 1) // 2, 9)
    for mode in ("rank", "count", "basis"):
        obj = Limited(m, a, b, r, k, mode=mode, levels=64, pad=0.0)
        x, lo, hi = obj.box(p)
        assert np.all(lo <= x) and np.all(x <= hi)
        np.testing.assert_allclose(x, obj.base(p), rtol=0, atol=2e-12)
        assert np.max(lo - truth) < 2e-12
        assert np.max(truth - hi) < 2e-12


@pytest.mark.parametrize("seed", range(120))
def test_active_queue_vs_independent_conflicts(seed):
    rng = np.random.default_rng(991 + seed)
    n, m = 1 + seed % 18, 1 + seed % 8
    block = 4
    z = rng.integers(0, 6, size=(3, n, m)).astype(float)
    low, v, high = np.sort(z, axis=0)
    cost = rng.integers(1, 20, size=(n, m))
    g = (n + block - 1) // block
    active = rng.integers(0, 2, size=g, dtype=np.int8).astype(bool)
    old = rng.integers(0, 2, size=v.shape, dtype=np.int8).astype(bool)
    caps = rng.integers(0, block * m * 14, size=g)
    paid, next_batch = extension("harmonic_check").decisions(
        v, low, high, cost, caps, block, old, active
    )
    for j in range(g):
        ix = slice(j * block, (j + 1) * block)
        if not active[j]:
            np.testing.assert_array_equal(paid[ix], old[ix])
            assert not next_batch[ix].any()
        else:
            target = fill(v[ix].ravel(), cost[ix].ravel(), caps[j])
            np.testing.assert_array_equal(paid[ix].ravel(), target)
            marked = conflicts(low[ix].ravel(), high[ix].ravel(), cost[ix].ravel(), caps[j], target)
            assert bool(next_batch[ix].any()) == bool(marked.any())
            if not marked.any():
                for point in (low, high):
                    current = fill(point[ix].ravel(), cost[ix].ravel(), caps[j])
                    np.testing.assert_array_equal(target, current)


@pytest.mark.parametrize("seed", range(76))
def test_adaptive_vs_exhaustive_exact_orders(seed):
    rng = np.random.default_rng(90118 + seed)
    m = (8, 13, 16, 31, 32)[seed % 5]
    n = 2 + seed % 11
    p = rng.dirichlet(np.full(m + 1, 3.0), size=n)
    k = 1 + seed % 8
    fee = rng.integers(1, 30, (n, m))
    block = 4
    cap = np.array([int(fee[i : i + block].sum() * 0.36) for i in range(0, n, block)])
    a, b = rng.dirichlet(np.ones(4) * 3, size=2)
    # A small off-support component and a zero on-support weight give every
    # position a chance to change the ranking, even when its prior is small.
    b[1] += b[0]
    b[0] = 0
    b *= 0.9
    a, b = np.r_[a, 0.0], np.r_[b, 0.1]
    direct = diagonal(p, a, b, k=k)
    nominal = direct / np.sqrt(fee)
    target = np.concatenate(
        [
            fill(nominal[i : i + block].ravel(), fee[i : i + block].ravel(), cap[i // block])
            for i in range(0, n, block)
        ]
    )
    for mode in ("rank", "count", "basis"):
        plan = Adaptive(m, a, b, 1, middle=2 if seed % 2 else 0, k=k, mode=mode, levels=64)
        res = plan.buy(p, fee, cap, block=block)
        np.testing.assert_array_equal(res.paid.ravel(), target)
        assert np.all(res.examined >= 1)
        assert np.all(res.exact == (res.level == len(plan.routines)))
        assert res.rounds.max() == res.calls


def test_repeated_ties_and_no_legal_purchase():
    n, m = 11, 32
    p = np.full((n, m + 1), 1 / (m + 1))
    fee = np.ones((n, m), int)
    cap = np.array([0, 5, 20])
    plan = Adaptive(m, [0.2, 0.8], [0.8, 0.2], 2, middle=4)
    result = plan.buy(p, fee, cap, block=5)
    assert result.paid[:5].sum() == 0
    assert result.paid[5, :5].all() and result.paid[5:10].sum() == 5
    assert result.paid[10, :20].all() and result.paid[10].sum() == 20
    assert result.exact[5:].all()


def test_input_validation():
    with pytest.raises(ValueError):
        Limited(3, [1], [1], 2)
    with pytest.raises(ValueError):
        Adaptive(4, [1], [1], 1, middle=1)
    with pytest.raises(ValueError):
        envelope(4, 2, 1, 1, "unknown")
    planner = Adaptive(8, [1], [1], 2)
    for x, c in (
        (np.zeros((2, 8), int), [0]),
        (np.ones((2, 8), int), [-1]),
        (np.ones((2, 8), float), [0]),
    ):
        with pytest.raises(ValueError):
            planner.buy(np.full((2, 9), 1 / 9), x, c)
