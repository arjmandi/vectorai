from functools import lru_cache
from itertools import product

import numpy as np
import pytest

from src.absence_policy import boundary
from src.rungs import (
    allowance,
    blocks,
    covered,
    parallel,
    realized,
    serial,
    waves_bound,
)


def check(a, b, c, cap, positive=True):
    opens = set()
    sizes = []

    def next_price(ids):
        assert len(set(ids)) == len(ids) and set(ids).isdisjoint(opens)
        opens.update(ids)
        sizes.append(len(ids))
        return b[ids]

    p = parallel(a, c, cap, next_price, positive=positive)
    q = serial(a, c, cap, b.__getitem__, positive=positive)
    assert p.order == q.order
    assert p.rounds == tuple(sizes)
    assert (p.stages == q.stages).all()
    assert p.spent == q.spent <= cap
    assert set(np.nonzero(q.stages)[0]) == opens
    assert len(p.rounds) <= waves_bound(c, c[p.stages > 0].sum())
    if positive:
        hi = covered(a, b, c, cap)
        v = realized(a, b, c, p.stages)
        gap = np.max(c * np.maximum.reduce((a, b, np.zeros(len(a)))))
        assert -1e-8 <= hi - v <= gap + 1e-8


@pytest.mark.parametrize("seed", range(60))
def test_prefix(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed * 31
    c = rng.integers(1, 2000, size=n) if seed % 2 else np.full(n, 5)
    for k in range(3):
        a, b = rng.integers(-2, 5, size=(2, n)) if k else rng.normal(size=(2, n))
        cap = int(rng.integers(0, 2 * c.sum() + 1))
        check(a, b, c, cap)
        check(a, b, c, cap, False)


def test_ties():
    for a, b in product(product([0.0, 1.0], repeat=2), product([-1.0, 1.0, 2.0], repeat=2)):
        for c in ([1, 1], [1, 2], [4, 1]):
            for k in range(sum(c) * 2 + 1):
                for positive in (True, False):
                    check(np.array(a), np.array(b), np.array(c), k, positive)


def test_slow_waves():
    for k in range(1, 16):
        n = (1 << k) - 1
        z = parallel(np.ones(n), np.ones(n, dtype=int), n, lambda x: np.zeros(len(x)))
        assert len(z.rounds) == k
        assert z.rounds == tuple(1 << (k - j - 1) for j in range(k))
        assert np.all(z.stages == 1)


def test_abandonment():
    # The upper price alone cannot pay for abandoning an extraordinarily good later decision.
    b = np.array([100.0])
    x = parallel([2], [5], 5, b.__getitem__)
    assert covered([2], b, [5], 5) == 10
    assert realized([2], b, [5], x.stages) == -480


def test_rejections():
    for c in ([], [0], [1.5], [-2], [[5]]):
        with pytest.raises(ValueError):
            allowance(c, 500)
    for budget in (0, 333, 1001, 0.9):
        with pytest.raises(ValueError):
            allowance([2], budget)
    assert allowance([1, 2, 3], 500) == 3
    with pytest.raises(ValueError):
        parallel([2], [3], -1, None)
    with pytest.raises(ValueError):
        parallel([2], [3], 3, lambda i: [np.nan])
    with pytest.raises(ValueError):
        waves_bound([2], 1)
    with pytest.raises(ValueError):
        realized([2], [3], [1], [4])


@pytest.mark.parametrize("seed", range(10))
def test_robust_other_orders(seed):
    rng = np.random.default_rng(seed)
    n = 100
    a, b = rng.normal(size=(2, n))
    c = rng.integers(2, 200, size=n)
    prob = rng.dirichlet([1, 2, 3], size=n)
    prior = rng.normal(size=prob.shape), prob
    for budget in [334, 400, 500, 625, 875, 1000]:
        cap = allowance(c, budget)
        for name in ("reserve", "jump", "half", "middle"):
            x = blocks(a, c, cap, b.__getitem__, name, prior=prior)
            assert x.spent == c @ x.stages <= cap
            if name == "jump":
                assert (x.stages % 2 == 0).all()


@pytest.mark.parametrize("seed", range(32))
def test_against_adaptive_optimum(seed):
    rng = np.random.default_rng(seed)
    n = 3
    cost = rng.integers(1, 6, size=n)
    a = rng.integers(-2, 3, size=n)
    b = np.sort(rng.integers(-3, 5, size=(n, 2)))
    prob = rng.dirichlet([1, 1], size=n)
    h = boundary(a, prob, b)
    np.testing.assert_allclose(h, a + (prob * np.maximum(0, b - h[:, None])).sum(1))
    cap = int(rng.integers(1, 2 * cost.sum() + 1))

    @lru_cache(None)
    def dp(state, left):
        best = 0.0
        for i, t in enumerate(state):
            if t == 3 or cost[i] > left:
                continue

            def cont(u, i=i):
                return dp(state[:i] + (u,) + state[i + 1 :], left - cost[i])

            if t == 0:
                v = a[i] + sum(prob[i, j] * cont(j + 1) for j in (0, 1))
            else:
                v = b[i, t - 1] + cont(3)
            best = max(best, v)
        return best

    exact = dp((0,) * n, cap)
    order = np.arange(n)
    upper = gain = price = diff = 0
    for bits in product([0, 1], repeat=n):
        mass = prob[order, bits].prod()
        later = b[order, bits]
        stage = parallel(h / cost, cost, cap, (later / cost).__getitem__).stages
        upper += mass * covered(h / cost, later / cost, cost, cap)
        gain += mass * ((stage > 0) @ a + (stage == 2) @ later)
        price += mass * realized(h / cost, later / cost, cost, stage)
        diff += mass * max(0, h.max(), later.max())
    assert gain == pytest.approx(price)
    assert gain - 1e-8 <= exact <= upper + 1e-8
    assert gain + diff >= upper - 1e-8
