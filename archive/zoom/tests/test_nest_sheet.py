from itertools import product

import numpy as np
import pytest

from src.claim_sheet import Topics
from src.nest_sheet import Joint, Layer, conflict, offers, restrictions


def paths(n, m):
    releases = np.asarray(list(product(range(m + 1), repeat=n)), np.int32)
    return releases, releases[:, None, :] <= np.arange(m)[None, :, None]


@pytest.mark.parametrize("seed", range(228))
def test_exact_mixed_objective_and_partial_certificates(seed):
    g = np.random.default_rng(seed + 1782)
    d = int(g.integers(1, 6))
    n = 2 + seed % 5
    m = 1 + int(g.integers(4))
    p = g.integers(0, 6, (n, d)) / 8
    q = g.integers((p * 8).astype(int), 8) / 8
    cost = g.integers(1, 10, n)
    w = g.integers(0, 7, d)
    levels = np.sort(g.integers(0, cost.sum() + 1, m))
    t = Topics(p, q, cost)
    _, plans = paths(n, m)
    valid = plans[np.all(plans @ cost <= levels, axis=1)]
    f = t.value(valid, w).sum(1)
    target = f.max()
    e = Joint(t, w, levels, probe=False, inner=1025, tol=1.0e-10)
    r = Joint(t, w, levels, probe=True, inner=1025, tol=1.0e-10, passes=1 + seed % 3)
    v = Joint(t, w, levels, probe=seed % 2 == 0, inner=1, steps=0, tol=1.0e-12)
    for fit in (e, r, v):
        last = fit.start()
        for stop in (0, 1, 7, 3000):
            s = fit.advance(stop)
            assert s.value >= last.value - 1.0e-10
            assert s.upper <= last.upper + 1.0e-9
            assert s.value <= target + 1.0e-9
            assert target <= s.upper + 1.0e-9
            assert fit.uncoupled <= fit.top + 1.0e-9
            assert not (s.views[:-1] & ~s.views[1:]).any()
            assert np.all(s.views @ cost <= levels)
            assert t.value(s.views, w).sum() == pytest.approx(s.value, abs=1.0e-11)
            last = s
        if fit is not v:
            assert last.gap < 2.0e-8
            assert target == pytest.approx(last.value, abs=2.0e-8)


@pytest.mark.parametrize("seed", range(150))
def test_screened_releases_and_incompatible_holes(seed):
    g = np.random.default_rng(seed + 8712)
    n = 5
    m = 3
    c = g.integers(1, 8, n)
    b = np.sort(g.integers(2, 26, m))
    ages, views = paths(n, m)
    allowed = g.random((m + 1, n)) > 0.36
    ok = np.all(allowed[ages, np.arange(n)], 1) & np.all(views @ c <= b, 1)
    left, z = restrictions(allowed, c, b)
    if left is None:
        assert not ok.any()
        return
    assert np.all(left[ages[ok], np.arange(n)])
    assert np.all((z == 0) | ((z == 1) == views[ok]))
    layers = []
    values = []
    for k in range(m):
        masks = np.asarray(list(product(range(2), repeat=n)), bool)
        masks = masks[(masks @ c <= b[k]) & np.all((z[k] == 0) | ((z[k] == 1) == masks), 1)]
        assert len(masks)
        value = masks @ g.standard_normal(n)
        winner = masks[np.argmax(value)]
        a = np.stack(
            [
                [np.max(value[masks[:, i] == bit], initial=-np.inf) for i in range(n)]
                for bit in (0, 1)
            ]
        )
        layers.append(Layer(z[k], winner, float(max(value)), float(max(value)), a))
        values.append(value)
    sell = offers(layers)
    for h in range(m + 1):
        for i in range(n):
            x = sum(float(layers[k].forced[int(k >= h), i]) for k in range(m))
            assert sell[h, i] == pytest.approx(x)
    loc, sites = conflict(layers, left)
    if len(sites):
        for k, i in zip(loc, sites, strict=True):
            assert left[: k + 1, i].any() and left[k + 1 :, i].any()
    else:
        witness = np.stack([a.shown for a in layers])
        assert np.any(np.all(witness == views[ok], axis=(1, 2)))


def test_empty_payoff_and_input_checks():
    t = Topics(np.zeros((3, 1)), np.zeros((3, 1)), np.ones(3, int))
    for b in ([2, 1], [-1], [], [0.5]):
        with pytest.raises(ValueError):
            Joint(t, [1], b)
    j = Joint(t, [1], [0, 2, 3])
    with pytest.raises(ValueError):
        j.advance(0)
    assert j.start().value == 0.0
    assert j.advance(10).gap == 0.0
    with pytest.raises(RuntimeError):
        j.start()
