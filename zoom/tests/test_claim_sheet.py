from itertools import product

import numpy as np
import pytest

from src.claim_mask import Requirements
from src.claim_sheet import Topics


@pytest.mark.parametrize("seed", range(228))
def test_exact_joint_solution_and_anytime_bounds(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 11)
    d = rng.integers(1, 6)
    p = rng.integers(0, 19, (n, d))
    q = p if seed % 3 == 0 else rng.integers(p, 19)
    cost = rng.integers(1, 10, n)
    sheet = Topics(p / 19, q / 19, cost)
    h = np.array(list(product([False, True], repeat=n)))
    prev = np.column_stack([np.zeros(len(h), bool), h[:, :-1]])
    u = np.where(prev[:, :, None], q, p)
    f = np.where(h[:, :, None], u, 19 - u).prod(1, dtype=np.int64)
    assert np.all(f.sum(0) == 19 ** int(n))
    for k in range(n):
        f[h[:, k]] += f[~h[:, k]]
    g = np.log(f / f[:1])
    v = (f - f[:1]) / np.maximum(1, f[-1:] - f[:1])
    w = rng.integers(0, 9, d) / 7.0

    def close(x, y):
        return np.testing.assert_allclose(x, y, atol=5.0e-13, rtol=5.0e-13)

    close(sheet.full, g[-1])
    close(sheet.gains(h), g)
    close(sheet.value(h, w), v @ w)
    lock = rng.choice((-1, 0, 1), p=(0.12, 0.76, 0.12), size=n)
    okay = ((h | (lock != 1)) & (~h | (lock != -1))).all(1)
    amount = h @ cost
    cap = int(rng.integers(cost[lock == 1].sum(), cost.sum() + 2))
    match = okay & (amount <= cap)
    price = 0.15 if seed % 2 else 0.0
    weights = np.vstack([w, rng.random(d)])
    caps = [cap, cost.sum(), cap]
    a, A = sheet.linear(weights, caps, lock, price)
    for k, b in enumerate(caps):
        best = (g @ weights.T - price * amount[:, None])[okay & (amount <= b)].max(0)
        close(a[:, k], best)
        close((sheet.gains(A[:, k]) * weights).sum(1) - price * (A[:, k] @ cost), best)
        assert np.all(A[:, k] @ cost <= b)
    exact = (v @ w)[match].max()
    remain = np.inf
    got = -np.inf
    for steps in (1, 3, 7, 5000):
        fit = sheet.optimize(
            w, cap, lock, nodes=steps, steps=seed % 4, tol=1.0e-12, per_topic=seed % 2 == 0
        )
        assert fit.upper >= exact - 5.0e-12
        assert fit.value <= exact + 5.0e-12
        assert fit.upper <= remain + 1.0e-11 and fit.value >= got - 1.0e-11
        remain, got = fit.upper, fit.value
        assert fit.value >= fit.improved - 1.0e-12 and fit.improved >= fit.linear - 1.0e-12
        assert fit.mask @ cost <= cap
        assert (fit.mask[lock == 1]).all() and not fit.mask[lock == -1].any()
        close(sheet.value(fit.mask, w), fit.value)
    assert remain - got < 1.1e-11


@pytest.mark.parametrize("seed", range(40))
def test_single_chain_and_unusual_rates(seed):
    rng = np.random.default_rng(seed + 567)
    n = int(rng.integers(15, 100))
    p = rng.uniform(0.0, 0.9, n)
    q = p + (1 - p) * rng.random(n)
    if seed % 4 == 0:
        q[::3] = p[::3]
        p[1::4] = 0
    if seed % 4 == 1:
        p *= 1.0e-10
        q = np.maximum(p, q)
    if seed % 4 == 2:
        q[:] = 1.0 - 1.0e-10
    cost = rng.integers(1, 9, n)
    a = Topics(p[:, None], q[:, None], cost)
    h = rng.uniform(size=(84, n)) < 0.67
    x = Requirements(p, q, cost)
    values = np.exp(x.evidence(h))
    np.testing.assert_allclose(np.exp(a.gains(h) - a.full)[:, 0], values, atol=1e-11, rtol=1e-10)
    r = a.optimize([1.0], 140, per_topic=True)
    assert r.gap < 2.0e-10


def test_reject_corrupt_inputs():
    good = np.ones((4, 2)) * 0.4
    with pytest.raises(ValueError):
        Topics(good, good / 2, [1] * 4)
    a = Topics(good, good, [1] * 4)
    for c in (-1, 3.8, True):
        with pytest.raises((ValueError, TypeError)):
            a.optimize([1, 1], c)
    for z in ([0, 3, -1, 0], [1] * 4, [0] * 3):
        with pytest.raises(ValueError):
            a.optimize([1, 1], 3, z)
    for x in ([1, -1], [1], [2, 1, np.inf], [1, np.nan]):
        with pytest.raises(ValueError):
            a.optimize(x, 2)
