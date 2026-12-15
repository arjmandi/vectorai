from functools import lru_cache
from itertools import product

import numpy as np
import pytest

from src.allotment import interleave, invoice, path, solve
from src.allowance import SCALE
from src.arrival import cheap, conditional, decode, prefix, prefix_targets


@pytest.mark.parametrize("seed", range(80))
@pytest.mark.parametrize("b", [0.0, 40.0, 2000.0])
def test_precedence(seed, b):
    rng = np.random.default_rng(seed)
    n, m = rng.integers(1, 5, 2)
    c = rng.integers(1, 30, (n, m))
    u = rng.integers(0, 8, (n, m)) * 0.125
    v = u.cumsum(1)
    lo = rng.integers(0, m, n)
    hi = np.array([rng.integers(a, m + 1) for a in lo])
    x, _ = path(c, v, lo, hi, patience=b)
    price = np.pad(c.cumsum(1), ((0, 0), (1, 0)))

    def worth(w, cost):
        return w * np.exp(-cost / b) if b else -w * cost

    @lru_cache(None)
    def opt(state):
        paid = sum(price[i, k] - price[i, lo[i]] for i, k in enumerate(state))
        values = []
        for i, k in enumerate(state):
            if k < hi[i]:
                tail = state[:i] + (k + 1,) + state[i + 1 :]
                values.append(worth(u[i, k], paid + c[i, k]) + opt(tail))
        return max(values) if values else 0.0

    expected = opt(tuple(lo))
    earned = 0.0
    seen = lo.copy()
    t = 0
    for i, k in x:
        assert k == seen[i]
        seen[i] += 1
        t += c[i, k]
        earned += worth(u[i, k], t)
    np.testing.assert_array_equal(seen, hi)
    assert abs(expected - earned) < 2e-10


@pytest.mark.parametrize("seed", range(40))
def test_cut(seed):
    rng = np.random.default_rng(seed)
    c = rng.integers(1, 15, (3, 4))
    v = rng.uniform(size=c.shape).cumsum(1)
    budget = [5, 10, 20, 30]
    for anchor in (0, 5):
        for kind in ("next", "density", "pooled"):
            # A longer session cannot alter any earlier display.
            d = interleave(c, v, budget, anchor=anchor, kind=kind, max_words=32)
            start = interleave(c, v, budget[:2], anchor=anchor, kind=kind, max_words=32)
            np.testing.assert_array_equal(d[:, :2], start)
            assert np.all(np.diff(d) >= 0)
            assert np.all(invoice(d, c).sum(0) <= 3 * np.array(budget))
            assert (invoice(d, c) <= 32).all()
        cv = np.pad(c.cumsum(1), ((0, 0), (1, 0)))
        val = np.pad(np.rint(v * SCALE).astype("i"), ((0, 0), (1, 0)))
        for locked in (True, False):
            d = solve(c, v, budget, anchor=anchor, max_words=32, lock=locked)
            prices = invoice(d, c)
            assert (prices.sum(0) <= 3 * np.array(budget)).all()
            lo = (c.cumsum(1) <= anchor).sum(1)
            for j, b in enumerate(budget):
                actual = val[np.arange(3), d[:, j]].sum()
                best = max(
                    sum(val[i, k] for i, k in enumerate(y))
                    for y in product(*[range(int(x), 5) for x in lo])
                    if sum(cv[i, k] for i, k in enumerate(y)) <= 3 * b
                    and max(cv[i, k] for i, k in enumerate(y)) <= 32
                )
                assert actual == best
                if locked:
                    lo = d[:, j]


@pytest.mark.parametrize("seed", range(25))
def test_arrivals(seed):
    rng = np.random.default_rng(seed)
    z = rng.uniform(-15, 8, (6, 40))
    cost = rng.integers(5, 500, z.shape)
    u = prefix(z, cost, 32)
    for law in ("mass", "posterior"):
        y = cheap(z, u, law)
        assert np.all(np.diff(y, axis=1) >= -1e-14)
        assert y.min() >= 0 and y.max() <= 1.0 + 1e-13
    bits = rng.integers(0, 16, u.shape, dtype="u1")
    targets = prefix_targets(bits, np.full(6, 4))
    h, r = conditional(targets)
    np.testing.assert_allclose(decode(h, "hazard"), targets, atol=1.0e-14)
    np.testing.assert_allclose(r * h, np.diff(targets, axis=1, prepend=0.0))
    assert np.all(r >= 0)
    assert np.all(h >= 0)
    assert np.all(h <= 1)


def test_invalid():
    x = np.arange(4).reshape(1, -1)
    with pytest.raises(ValueError):
        path(x, x, [0], [3])
    with pytest.raises(ValueError):
        path(x + 1, x, [0], [7])
    with pytest.raises(ValueError):
        solve(x + 1, x, [0, 1], anchor=3)
    with pytest.raises(ValueError):
        solve(x + 1, x[:, ::-1], [5, 10])
    with pytest.raises(ValueError):
        path(x + 1, x, [4], [2])
    with pytest.raises(ValueError):
        conditional(np.array([[[1.0], [0.2]]]))
    with pytest.raises(ValueError):
        prefix_targets(np.array([[7]]), np.array([2]))
