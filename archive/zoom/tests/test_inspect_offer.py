from functools import lru_cache
from itertools import product

import numpy as np
import pytest

from src.inspect_offer import Proposal, serve


def make(rng, m, h, n=1):
    p = rng.dirichlet(np.ones(h), size=(n, m))
    prize = rng.random((n, m, h)) * rng.uniform(0.5, 2.0)
    free = rng.random((n, m))
    alt = rng.dirichlet(np.ones(h), size=(n, m))
    prior = rng.dirichlet(np.ones(m + 1), size=n)[:, :-1]
    d = (alt / p - 1) * prior[..., None]
    return Proposal(free, p, prize, d, prize > 0.5)


def brute(b, c, state, depth, flat, batch=False):
    """Enumerate policies using the actual posterior transition probabilities."""
    m, h = b.prob.shape[1:]

    def denominator(t):
        return 1 + sum(b.delta[0, i, j] for i, j in enumerate(t) if j >= 0)

    root = denominator(state)

    def end(t):
        return max(b.base[0, i] if j < 0 else b.pay[0, i, j] for i, j in enumerate(t))

    @lru_cache(None)
    def value(t, d):
        scale = denominator(t)
        highest = end(t) / scale
        if not d:
            return highest
        for i, j in enumerate(t):
            if j != -1:
                continue
            y = -c[i] * (root / scale if flat else 1.0)
            for k in range(h):
                u = (*t[:i], k, *t[i + 1 :])
                prob = b.prob[0, i, k] * denominator(u) / scale
                y += prob * value(u, d - 1)
            highest = max(highest, y)
        return highest

    if batch:
        v = end(state)
        for mask in product([0, 1], repeat=m):
            names = [i for i in range(m) if state[i] < 0 and mask[i]]
            price = sum(c[i] for i in names)
            y = 0.0
            for marks in product(range(h), repeat=len(names)):
                row = list(state)
                prob = 1.0
                for i, k in zip(names, marks, strict=True):
                    row[i] = k
                    prob *= b.prob[0, i, k]
                y += prob * (end(row) - price * denominator(row))
            v = max(y, v)
        return v
    return value(state, depth) * root


@pytest.mark.parametrize("seed", range(140))
def test_exact_and_skip(seed):
    rng = np.random.default_rng(seed)
    m = rng.integers(1, 5)
    h = rng.integers(1, 5)
    b = make(rng, m, h)
    if seed % 3 == 0:
        b.pay[:] = np.round(b.pay * 2.0) / 2.0
    fee = rng.random((1, m)) * 0.4
    known = np.where(rng.random((1, m)) < 0.7, -1, rng.integers(h, size=(1, m)))
    for mode in ("adaptive", "flat", "batch"):
        for horizon in [4, 1] if mode == "adaptive" else [4]:
            act, y, _ = b.decide(fee, known, horizon, mode, True)
            all_act, other, _ = b.decide(fee, known, horizon, mode, False)
            v = brute(b, fee[0], tuple(known[0]), horizon, mode == "flat", mode == "batch")
            np.testing.assert_allclose(v, y[0, 0], atol=2e-11, rtol=0.0)
            np.testing.assert_allclose(y, other, atol=2e-11, rtol=0.0)
            np.testing.assert_array_equal(act, all_act)
            assert not (act[known >= 0]).any() and y[0, 0] >= y[0, 1] - 1e-12


@pytest.mark.parametrize("seed", range(96))
def test_rounds(seed):
    rng = np.random.default_rng(seed)
    n, m, h = 3, int(rng.integers(1, 7)), int(rng.integers(1, 4))
    law = make(rng, m, h, n)
    fee = rng.random((n, m)) * 0.5
    actual = rng.integers(h, size=(n, m))

    def run(screen, mode, horizon=4):
        paid = np.zeros((n, m), bool)

        def get(i, j):
            assert not paid[i, j].any()
            paid[i, j] = True
            return actual[i, j]

        ans = serve(law, fee, get, horizon, mode, screen)
        np.testing.assert_array_equal(paid, ans.step > 0)
        np.testing.assert_array_equal(ans.seen, np.where(paid, actual, -1))
        assert not (ans.upgraded & ~paid[np.arange(n), ans.which]).any()
        assert ans.step.max() <= (1 if mode in ("batch", "independent") else m)
        return ans

    a = run(True, "adaptive")
    b = run(False, "adaptive")
    np.testing.assert_array_equal(a.step, b.step)
    np.testing.assert_allclose(a.estimate, b.estimate)
    assert a.log[:, 0].sum() <= b.log[:, 0].sum()
    c = run(False, "batch")
    if m <= 4:
        assert (b.estimate[:, 0] >= c.estimate[:, 0] - 1e-10).all()
    run(False, "independent")
    run(False, "flat")
    run(True, "adaptive", 1)


def test_unknown():
    law = make(np.random.default_rng(42), 1, 3)
    for seen in [np.array([[3]]), np.ones((1, 1)), np.array([[-2]])]:
        with pytest.raises(ValueError):
            law.decide(np.zeros((1, 1)), seen)
    law.delta[:] = 1.0
    with pytest.raises(ValueError):
        law.decide(np.zeros((1, 1)), np.array([[-1]]))
