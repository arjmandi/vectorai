from itertools import product

import numpy as np
import pytest

from src.native import extension
from src.nest_cost import Lattice, allot
from src.nest_reduce import Reduced
from src.nest_sheet import restrictions


@pytest.mark.parametrize("seed", range(140))
def test_three_dimensional_forced_optima(seed):
    g = np.random.default_rng(seed + 1914)
    n = 2 + seed % 5
    x = g.integers(-5, 9, (4, n)).astype(float)
    fee = g.integers(0, 8, (4, n, 3))
    ok = g.random((4, n)) > 0.36
    b = g.integers(0, 14, 3)
    latest = g.integers(0, 4, n)
    fee[latest, np.arange(n)] = 0
    ok[latest, np.arange(n)] = True
    order = np.array(list(product(range(4), repeat=n)))
    valid = ok[order, np.arange(n)].all(1) & np.all(fee[order, np.arange(n)].sum(1) <= b, 1)
    order = order[valid]
    value = x[order, np.arange(n)].sum(1)
    best, winner, force = extension("nest_cost").run(x, fee, ok, b.tolist())
    assert value.max() == best
    assert np.any(np.all(order[value == best] == winner, axis=1))
    for k, i in product(range(4), range(n)):
        assert force[k, i] == np.max(value[order[:, i] == k], initial=-np.inf)


@pytest.mark.parametrize("seed", range(240))
def test_all_nested_masks_against_common_upper(seed):
    g = np.random.default_rng(375 + seed)
    n = 2 + seed % 5
    d = int(g.integers(1, 5))
    p = g.integers(0, 5, (n, d)) / 6
    q = g.integers(np.round(p * 6).astype(int), 6) / 6
    cost = g.integers(1, 6, n) * (1 + seed % 3)
    caps = np.sort(g.integers(0, 2 * cost.sum(), 3))
    w = g.random(d)
    t = Reduced(p, q, cost)
    order = np.array(list(product(range(4), repeat=n)))
    inputs = g.random((4, n)) > 0.37
    inputs[3] = True
    if seed % 3 == 0:
        k = g.integers(0, 4, n)
        inputs[k, np.arange(n)] = True
        ok0 = order[inputs[order, np.arange(n)].all(1)]
        chosen = ok0[int(g.integers(0, len(ok0)))]
        caps = np.maximum(caps, (chosen[None, :] <= np.arange(3)[:, None]) @ cost)
        inputs[3, chosen != 3] = False
    allowed, z = restrictions(inputs, cost, caps)
    assert allowed is not None
    age = order[allowed[order, np.arange(n)].all(1)]
    plans = age[:, None, :] <= np.arange(3)[None, :, None]
    valid = np.all(plans @ cost <= caps, 1)
    age, plans = age[valid], plans[valid]
    ref = plans[int(g.integers(0, len(plans)))]
    actual = t.value(plans, w).sum(1)
    gain = (allot(t, w, z, ref) + allot(t, w, z, ref, reverse=True)) * 0.5
    for limit in (32, 36000000):
        lat = Lattice(t, w, caps, allowed, z, cells=limit, drop=True)
        a = lat.evaluate(gain)
        target = lat.base + (plans * gain).sum(axis=(1, 2))
        assert np.all(target >= actual - 1.0e-10)
        match = np.all(plans == ref, axis=(1, 2))
        np.testing.assert_allclose(target[match], actual[match], atol=1.0e-10)
        assert a.score >= target.max() - 1.0e-10
        assert np.all(a.forced[age, np.arange(n)] >= target[:, None] - 1.0e-10)
        if not a.zeros:
            assert a.score == pytest.approx(target.max(), abs=1.0e-10)
            assert np.any(np.all(plans == a.mask, axis=(1, 2)))
            for h, i in product(range(4), range(n)):
                assert a.forced[h, i] == pytest.approx(
                    np.max(target[age[:, i] == h], initial=-np.inf), abs=1.0e-10
                )


def test_native_invalid_shapes():
    x = np.zeros((4, 2))
    fee = np.ones((4, 2, 3))
    ok = np.ones_like(x)
    for args in [(x, fee, ok), (x, np.zeros((4, 3)), ok), (x, fee, -ok[:-1])]:
        with pytest.raises(ValueError):
            extension("nest_cost").run(*args, [1, 1, 1])
