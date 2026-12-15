from fractions import Fraction

import numpy as np
import pytest

from src.gallery import Gallery, charge
from src.gallery_flow import balance
from src.gallery_policy import decide, menu, priority


def reference(g, h, limits, order, policy):
    b = g.boundaries
    shown = np.zeros(len(b) - 1, bool)
    amount = np.zeros(len(shown), np.int64)
    amount[g.positions] = g.mass
    offers = []
    for cap in limits:
        while True:
            best = 0
            active = None
            old = int(charge(b, shown, h)[2])
            for u in order:
                j = g.positions[u]
                if shown[j]:
                    continue
                trial = shown.copy()
                trial[j] = True
                s = np.flatnonzero(trial)
                for a, c in zip(s[:-1], s[1:], strict=True):
                    if b[c] - b[a + 1] <= h:
                        trial[a + 1 : c] = True
                cost = int(charge(b, trial, h)[2])
                if cost > cap:
                    continue
                if policy == 0:
                    shown = trial
                    continue
                credit = amount[trial & ~shown].sum() if policy == 2 else amount[j]
                assert cost > old
                value = Fraction(int(credit), cost - old)
                if value > best:
                    best = value
                    active = trial
            if policy == 0 or active is None:
                break
            shown = active
        offers.append(shown.copy())
    return np.stack(offers)


@pytest.mark.parametrize("seed", range(200))
def test_buyers(seed):
    r = np.random.default_rng(seed)
    n = int(r.integers(1, 14))
    g = Gallery.prepare(
        np.r_[0, np.cumsum(r.integers(1, 6, n))], r.permutation(n), r.integers(0, 8, n)
    )
    h = int(r.integers(0, 12))
    w = np.array([2, 4, 10, 14, 20, 45])
    out, upper, table = menu(g, h, w)
    for k in ("short", "local", "high", "fill", "current", "bridge"):
        policy = {"current": 1, "bridge": 2}.get(k, 0)
        if policy:
            order = np.arange(len(g.positions))
        else:
            order = table.order if k == "fill" else priority(g, h, k)
        s = reference(g, h, w, order, policy)
        assert np.array_equal(out[k].show, s)
        assert np.all(out[k].gain <= upper + 1e-12)
    if not h:
        for key in ("local", "fill", "current", "bridge"):
            assert np.array_equal(out["short"].show, out[key].show)


@pytest.mark.parametrize("seed", range(120))
def test_dual(seed):
    r = np.random.default_rng(seed + 991)
    n = int(r.integers(1, 40))
    g = Gallery.prepare(
        np.r_[0, np.cumsum(r.integers(1, 4, n))], r.permutation(n), r.integers(0, 10, n)
    )
    c = g.chain(int(r.integers(0, 18)))
    w, b = c.gain, c.rebate[1:]
    v = c.solve().release
    true = v[:, 0] / v[:, 1]
    last = float("inf")
    for steps in (0, 1, 2, 4, 32):
        z = balance(c, steps)
        phi = np.sum(w * z.clock**2)
        assert phi <= last + 1e-9
        last = phi
        assert np.all(z.left >= 0) and np.all(z.left <= b)
        assert np.sum(w * (true - z.clock) ** 2) <= 2 * z.gap + 1e-9
        assert np.all(np.abs(true - z.clock) <= z.radius + 1e-9)
        assert phi >= np.sum(w * true**2) - 1e-9
    assert np.allclose(balance(c, 32, balance(c, 32).left).clock, balance(c, 64).clock)


def test_purchases_invalid():
    g = Gallery.prepare([0, 5, 8], [0, 1], [9, 6])
    with pytest.raises(ValueError):
        decide(g, 0, [100], [1, 1])
    with pytest.raises(ValueError):
        decide(g, 0, [20, 10])
    with pytest.raises(ValueError):
        decide(g, 0, [15], policy=3)
    with pytest.raises(ValueError):
        balance(g.chain(2), 5, [3])
    with pytest.raises(ValueError):
        balance(g.chain(2), -1)
    with pytest.raises(ValueError):
        priority(g, 0, "later")
