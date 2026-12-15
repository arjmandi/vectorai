from itertools import product

import numpy as np
import pytest

from src.nest_check import verify
from src.nest_cost import allot
from src.nest_price import Priced, TwoLimits
from src.nest_reduce import Reduced
from src.nest_sheet import restrictions


def cases(seed):
    rng = np.random.default_rng(7633 + seed)
    n = 2 + seed % 5
    k = int(rng.integers(1, 6))
    cost = rng.integers(1, 18, n)
    if seed % 9 == 0:
        cost[0] = 100
    caps = np.sort(rng.integers(1, max(2, cost.sum()), 3))
    p = rng.integers(0, 8, (n, k)) / 10
    q = rng.integers(np.round(p * 10).astype(int), 10) / 10
    w = rng.integers(0, 4, k) / 3
    if seed % 4 == 0:
        q = p.copy()
    t = Reduced(p, q, cost)
    order = np.array(list(product(range(4), repeat=n)))
    masks = order[:, None, :] <= np.arange(3)[None, :, None]
    return t, w, caps, order, masks, rng


@pytest.mark.parametrize("seed", range(240))
def test_priced_forced_bounds(seed):
    t, w, caps, order, masks, g = cases(seed)
    witness = order[int(g.integers(len(order)))]
    allow = g.random((4, t.n)) > 0.3
    allow[witness, np.arange(t.n)] = True
    caps = np.maximum(caps, (witness[None, :] <= np.arange(3)[:, None]) @ t.cost)
    allow, z = restrictions(allow, t.cost, caps)
    ok = allow[order, np.arange(t.n)].all(1) & ((masks @ t.cost) <= caps).all(1)
    first = masks[ok][0]
    gain = allot(t, w, z, first)
    if seed % 2:
        gain = g.normal(size=(3, t.n)) * (z == 0)
    solver = TwoLimits(t, w, caps, allow, z, 1200000)
    actual = solver.base.base + (gain * masks[ok]).sum(axis=(1, 2))
    for variant in solver.versions:
        last = np.full(allow.shape, np.inf)
        for sol in solver.offers(gain, variant, 7):
            assert sol.total >= max(actual) - 1e-8
            assert np.all(sol.bound[order[ok], np.arange(t.n)] >= actual[:, None] - 1e-8)
            last = np.minimum(last, sol.bound)
            assert np.all(last[order[ok], np.arange(t.n)] >= actual[:, None] - 1e-8)
            assert sol.price >= 0 and sol.cells <= 1200000
            if sol.excess <= 0:
                assert np.all(sol.shown @ t.cost <= caps)
                assert np.any(np.all(masks[ok] == sol.shown, axis=(1, 2)))
            matches = solver.base.base + (gain * sol.shown).sum()
            assert sol.total == pytest.approx(matches - sol.excess * sol.price, abs=1e-8)


@pytest.mark.parametrize("seed", range(310))
def test_priced_paths(seed):
    t, w, caps, _, masks, g = cases(seed + 7111)
    mask = masks[np.all((masks @ t.cost) <= caps, axis=1)]
    values = t.value(mask, w).sum(1)
    best = max(values)
    all_rows = np.array(list(product((True, False), repeat=t.n)))
    rewards = t.value(all_rows, w)
    single = np.argmax(np.where(all_rows @ t.cost <= caps[:, None], rewards, -np.inf), axis=1)
    own = all_rows[single]
    seed_mask = np.logical_and.accumulate(own[::-1], axis=0)[::-1]
    for cells, minutes in ((int(g.integers(50, 1500)), 1), (512, 12)):
        search = Priced(
            t, w, caps, inner=513, reserve=65, tol=1e-9, passes=2, cells=cells, price_steps=minutes
        )
        old = search.resume(own, rewards[single], seed_mask)
        for cut in (0, 1, 7, 5000):
            x = search.advance(cut)
            assert x.upper <= old.upper + 1e-8
            assert old.value <= x.value + 1e-8
            assert x.value <= best + 1e-8 and best <= x.upper + 1e-8
            assert max(search.buffer, search.states) <= cells
            assert verify(t.p, t.q, w, t.cost, x, caps) <= 1e-8
            old = x
        assert old.gap <= 1e-8


def test_bad_cap():
    t, w, caps, *_ = cases(3)
    with pytest.raises(ValueError):
        Priced(t, w, caps, price_steps=0)
