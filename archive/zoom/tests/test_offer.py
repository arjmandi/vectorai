from itertools import product

import numpy as np
import pytest

from src.offer import Menu, actions, bounds, realized, threshold
from src.opportunity import Distribution, design, signal


def fake(r, n, k, w=2, c=3):
    def law():
        x = r.lognormal(0, 1.3, size=(n, k, w, c))
        return x / x.sum(-1, keepdims=True)

    t = r.random((n, k + 1))
    return Distribution.make(
        (t / t.sum(1, keepdims=True))[:, :k],
        r.random((n, k)),
        law(),
        law(),
        law(),
        r.random((n, k, w, c)),
    ).verify()


def enumerate_outcomes(d, arm, h, only):
    # Independent first-principles calculation by positive-source probability,
    # including the denominator of the posterior for each observation.
    k = len(arm)
    value = 0.0
    outcomes = [range(d.null.shape[-1]) if v else (-1,) for v in arm]
    for event in product(*outcomes):
        weights = []
        for true in range(k):
            m = d.prior[0, true]
            for cand, t in enumerate(arm):
                if not t:
                    continue
                m *= (d.positive if true == cand else d.null)[0, cand, t - 1, event[cand]]
            weights.append(m)
        outside = 1 - d.prior[0].sum()
        for cand, t in enumerate(arm):
            if t:
                outside *= d.null[0, cand, t - 1, event[cand]]
        all_ = sum(weights) + outside
        best = 0.0
        for j, t in enumerate(arm):
            if t:
                loc = (0, j, t - 1, event[j])
                u = d.revised[loc] if only else max(d.original[loc], d.revised[loc])
                quality = u / d.positive[loc]
            elif only and any(arm):
                continue
            else:
                quality = d.cheap[0, j]
            best = max(best, (quality + h) * (weights[j] / all_))
        value += all_ * best
    return value


@pytest.mark.parametrize("seed", range(77))
def test_law(seed):
    r = np.random.default_rng(seed)
    k = [1, 2, 4][seed % 3]
    d = fake(r, 1, k)
    menu = Menu.from_order(r.random((1, k)), r.integers(10, 95, (1, k, 2)))
    h = r.random()
    only = bool(seed % 2)
    result = menu.estimate(d, h, only)
    for t, arm in enumerate(menu.plan[0]):
        expected = enumerate_outcomes(d, arm, h, only)
        assert np.isclose(result[0, t], expected, atol=2.0e-13, rtol=0.0)
        assert np.isclose(menu.cost[0, t], int(menu.cost[0, t]))
        if not only:
            assert expected >= result[0, 0] - 1.0e-12
            for j in np.flatnonzero(arm):
                sub = arm.copy()
                sub[j] = 0
                ix = np.flatnonzero((menu.plan[0] == sub).all(-1))
                if len(ix):
                    assert expected >= result[0, ix[0]] - 1.0e-12


@pytest.mark.parametrize("seed", range(51))
def test_piecewise(seed):
    r = np.random.default_rng(seed)
    k = 1 + seed % 9
    m = 3 + seed % 4
    a = np.exp(r.normal(0, 5, (k, m)))
    x = r.lognormal(0, 2, size=a.shape)
    p = x / x.sum(axis=1, keepdims=True)
    floor = float(r.lognormal())
    knots, s = threshold(p, a, floor)
    assert np.all(np.diff(s) >= -1.0e-12)
    total = s @ np.diff(knots)
    assert np.isclose(knots[-1], np.sum(np.maximum(0, a - floor) * p))
    expected = 0.0
    points = np.unique(np.r_[floor, a[a > floor]])
    for start, end in zip(points, points[1:], strict=False):
        expected += (end - start) * (1.0 - np.prod(np.sum(p * (a <= start), axis=1)))
    assert np.isclose(total, expected, rtol=1.0e-8, atol=1.0e-8)
    for count in (1, 2, 8, 32, 256):
        low, high = bounds(knots, s, count)
        assert low <= total + 1.0e-8 and high >= total - 1.0e-8
        assert high - low <= knots[-1] * (1.0 - 1 / k) / count + 1.0e-8


def test_tail():
    mass = np.array([[1.0, 1.0e-25], [1.0, 1.0e-20]])
    pay = np.array([[0, 1.0e25], [0, 2.0e20]])
    k, s = threshold(mass, pay)
    assert np.isclose(np.diff(k) @ s, 3.0)
    assert bounds(*threshold([[1.0]], [[1.0]], 2.0), 4) == (0.0, 0.0)


@pytest.mark.parametrize("seed", range(50))
def test_observation(seed):
    r = np.random.default_rng(seed)
    n, k = 9, 8
    costs = r.integers(10, 311, size=(n, k, 4))
    t = Menu.from_order(r.random((n, k)), costs)
    assert t.plan.shape == (n, 137, k) and t.prefix.sum() == 17
    lab = fake(r, n, k, 4, 6)
    w = r.integers(0, 6, size=costs.shape)
    z = bool(seed % 2)
    alpha = r.random()
    val = t.estimate(lab, alpha, z)
    separable = t.additive(val)
    h, which = realized(lab, t.plan, w, alpha, z)
    m = r.integers(0, 137, n)
    i = np.arange(n)
    out = t.choose(lab, m, w, alpha, z)
    assert np.array_equal(h[i, m], out[0]) and np.array_equal(which[i, m], out[1])
    panel = t.plan[i, m]
    charge = np.sum(
        np.where(
            panel, np.take_along_axis(costs, np.maximum(0, panel - 1)[..., None], 2)[:, :, 0], 0
        ),
        1,
    )
    np.testing.assert_array_equal(t.cost[i, m], charge)
    unavailable = np.where(panel[:, :, None] == np.arange(1, 5), w, -90)
    got = t.choose(lab, m, unavailable, alpha, z)
    np.testing.assert_array_equal(out, got)
    np.testing.assert_allclose(separable[:, :33], val[:, :33])
    for j in range(33, 137):
        parts = t.index[j][t.index[j] > 0]
        np.testing.assert_allclose(
            separable[:, j], val[:, parts].sum(1) - (len(parts) - 1) * val[:, 0]
        )


def test_lenses():
    cheap = np.array([[[0, 5]]])
    reply = np.array([[[6, 12, 2, 1], [1, 8, 10, 2], [0, 5, 11, 4]]])
    assert signal(cheap, reply).tolist() == [[0, 7, 8]]
    with pytest.raises(ValueError):
        signal(cheap, -reply)
    with pytest.raises(ValueError):
        actions(3)
    with pytest.raises(ValueError):
        threshold([[0.1]], [[2.0]])
    n, k = 8, 8
    x = np.tile([0, 2, 0, 0.1, 1, 1], (n, k, 1)).astype("d")
    a = dict(
        prior=np.ones((n, k)),
        head=x,
        lead=np.ones(n),
        lengths=np.full((n, k), 10),
        question=np.full(n, 10),
        initial=np.ones((n, k)),
        last=np.ones((n, k)),
    )
    real = design(a, 2)
    x[:, 2:] = np.nan
    altered = design(a, 2)
    for u, v in zip(real, altered, strict=True):
        np.testing.assert_array_equal(u, v)
    with pytest.raises(ValueError):
        design(a, 4)
