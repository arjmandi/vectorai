from itertools import product

import numpy as np
import pytest

from src.lupine import Layout, Space
from src.mulberry import Page


def enumerate_sets(p, layout, z, bias, limit, single):
    # No field equations. Locate and sum every configuration independently.
    n = len(p.ids)
    u = np.zeros(len(layout.position))
    v = u.copy()
    counts = np.zeros(7)
    best = np.full(7, -np.inf)
    options = [set() for _ in range(7)]

    def step(unit, after):
        if unit and not p.witness(unit, limit):
            return
        k = len(unit)
        q = layout.convert(unit)
        logscore = bias[k] + z[q[:, 0], 0].sum() + z[q[:, 1], 1].sum()
        w = np.exp(logscore)
        counts[k] += w
        u[q[:, 0]] += w
        v[q[:, 1]] += w
        if logscore > best[k] + 1e-10:
            best[k] = logscore
            options[k].clear()
        if logscore >= best[k] - 1e-10:
            options[k].add(unit)
        if k < (1 if single else 6):
            for a in range(after, n):
                for b in range(a + 1, n + 1):
                    step((*unit, (a, b)), b)

    step((), 0)
    total = counts.sum()
    return np.log(total), np.column_stack((u, v)) / total, counts / total, best, options


def check_page(p, z, bias, limit, single):
    layout = Layout.make(p)
    space = Space.make([layout])
    result = space.solve(z, bias[None], limit, single, True)
    space.verify(result)
    ref = enumerate_sets(p, layout, z, bias, limit, single)
    for x, y in zip(
        (result.logz[0], result.marginals, result.probabilities[0], result.best[0]),
        ref[:4],
        strict=True,
    ):
        assert np.allclose(x, y, rtol=2e-12, atol=2e-15)
    for k in np.flatnonzero(np.isfinite(ref[3])):
        unit = result.choice(layout, 0, 0, k)
        assert unit in ref[4][k]
        assert (result.path[0, k - 1, k:] == -1).all() if k else True


def test_repeated_contained_crossing_and_zero_cost_windows():
    rng = np.random.default_rng(38)
    for costs in product(range(3), repeat=4):
        p = Page(
            np.array([1, 1 if costs[0] == 1 else 2, 3, 6]),
            np.asarray(costs),
            ((1, 4), (1, 3), (0, 3), (0, 3), (1, 2)),
        )
        n = np.count_nonzero(costs)
        for limit in (1, 3, 30):
            z = rng.normal(size=(n, 2)) * 7
            b = np.r_[0.0, rng.normal(size=6) * 5]
            check_page(p, z, b, limit, False)
            check_page(p, z, b, limit, True)


def test_ties_absence_numerical_range_and_long_answers():
    p = Page(np.arange(7), np.ones(7, int), ((0, 5), (2, 7), (0, 5), (2, 4)))
    zeros = np.zeros((7, 2))
    check_page(p, zeros, np.zeros(7), 2, False)
    z = np.tile([[-44.0, 44.0], [44.0, -44.0]], (4, 1))[:7]
    check_page(p, z, np.array([0, 44, -44, 0, -np.inf, 5, 0]), 3, False)
    check_page(p, np.full_like(z, -np.inf), np.zeros(7), 3, False)
    q = Page(np.arange(7), np.ones(7, int), ((0, 7),))
    check_page(q, z, np.zeros(7), 3, False)
    blank = Page(np.arange(0), np.arange(0), ())
    check_page(blank, zeros[:0], np.zeros(7), 30, False)


def test_directional_derivatives_and_several_pages():
    rng = np.random.default_rng(811)
    ref = Page(
        np.arange(9), np.array([3, 1, 1, 0, 4, 0, 1, 1, 2]), ((0, 3), (1, 6), (2, 7), (8, 9))
    )
    blank = Page(np.arange(2), np.array([-1, -1]), ())
    items = [Layout.make(p) for p in (ref, blank, ref, blank, blank)]
    space = Space.make(items)
    x = rng.normal(size=space.mask.shape)
    b = rng.normal(size=(len(items), 7))
    b[:, 0] = 0
    for single in (True, False):
        y = space.solve(x, b, 5, single, True)
        space.verify(y)
        for j in (0, 2):
            lo, hi = space.ptr[j : j + 2]
            target = enumerate_sets(ref, items[j], x[lo:hi], b[j], 5, single)
            assert np.allclose(y.logz[j], target[0])
            assert np.allclose(y.marginals[lo:hi], target[1])
            for k in np.flatnonzero(np.isfinite(target[3])):
                assert y.choice(items[j], lo, j, k) in target[4][k]
        for _ in range(15):
            u, v = rng.normal(size=x.shape), rng.normal(size=b.shape)
            v[:, 0] = 0
            h = 1e-5
            hi = space.solve(x + h * u, b + h * v, 5, single).logz.sum()
            lo = space.solve(x - h * u, b - h * v, 5, single).logz.sum()
            expected = (u * y.marginals).sum() + (v * y.probabilities).sum()
            assert abs((hi - lo) / (2 * h) - expected) < 1e-8


def test_stability_against_uncompressed_mass_full_input_and_mask():
    rng = np.random.default_rng(7)
    costs = rng.integers(0, 4, 320)
    ids = np.cumsum(rng.integers(0, 2, 320))
    p = Page(ids, costs, ((0, 116), (32, 152), (142, 262), (190, 307), (213, 320)))
    layout = Layout.make(p)
    s = Space.make([layout])
    for h in (1, 3, 11, 30, 256):
        z = rng.uniform(-43, 43, size=(320, 2))
        b = np.r_[0, rng.uniform(-43, 43, size=6)]
        reference = p.field.mass(h, *np.exp(z).T, np.ones(320, bool))[0] * np.exp(b)
        y = s.solve(z[layout.position], b[None], limit=h, decode=True)
        s.verify(y)
        assert abs(np.log(reference.sum()) - y.logz[0]) < 1e-12
        assert np.allclose(reference / reference.sum(), y.probabilities[0], rtol=1e-11, atol=1e-210)
        for k in np.flatnonzero(np.isfinite(y.best[0, 1:])) + 1:
            assert p.witness(y.choice(layout, 0, 0, k), h)
    with pytest.raises(ValueError):
        s.solve(np.ones(s.mask.shape) * 45, b[None])
    s.bounds[0, 1] = 9999
    with pytest.raises(ValueError):
        s.solve(z[layout.position], b[None])
