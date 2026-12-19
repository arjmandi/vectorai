from math import comb

import numpy as np
from numpy.testing import assert_allclose

from src.lantana_field import STATS, channels, curves, gram, mixed, moments, sparse


def test_integral_and_gram_independent_quadrature():
    rng = np.random.default_rng(42)
    for m in range(1, 13):
        b = rng.normal(size=(2, m, m, 3))
        t, q = np.polynomial.legendre.leggauss(m + 2)
        t = (t + 1) / 2
        q = q / 2
        f = np.stack([comb(m - 1, k) * t**k * (1 - t) ** (m - 1 - k) for k in range(m)])
        g = np.einsum("nikj,kt->nitj", b, f)
        a, r, s = moments(b)
        assert_allclose(a, (g * q[:, None]).sum(2), atol=2e-14)
        assert_allclose(r**2, (g**2 * q[:, None]).sum(2), atol=2e-14)
        assert_allclose(s**2, ((g - a[:, :, None]) ** 2 * q[:, None]).sum(2), atol=2e-14)
        assert_allclose(gram(m).sum(), 1)


def test_same_endpoints_and_canceling_derivatives():
    z = np.array([[0, 1, -1, 0], [0, 1, 1, 0], [0, 0, 0, 0]], float)[:, :, None]
    yes, no = curves(z, 2)
    a, r, s = moments(yes - no)
    assert_allclose(a[:, :, 0], [[1, -1], [0, 0], [0, 0]])
    assert_allclose(r[:, :, 0] ** 2, [[1, 1], [1 / 3, 1 / 3], [0, 0]])
    assert_allclose(s[1] ** 2, 1 / 3)


def test_short_menu_exact_for_pairwise_effects():
    rng = np.random.default_rng(124)
    for m in range(1, 13):
        x = np.array([[(s >> k) & 1 for k in range(m)] for s in range(1 << m)])
        z = np.einsum("si,nijc,sj->nsc", x, rng.normal(size=(2, m, m, 3)), x)
        z += rng.normal(size=(2, 1, 3))
        h, low = curves(z, m)
        assert_allclose(h - low, sparse(z, m), atol=1e-12)


def test_short_menu_cannot_see_unread_subset():
    v = np.zeros((1, 16, 3))
    w = np.zeros((1, 4, 2))
    r, err = mixed(4, v, w)
    assert err.max() == 0
    v[0, 3, :] = [4, 0, 0]
    t, more = mixed(4, v, w)
    assert more[0, 3] > 0
    for k in ("geometry", "single", "edges", "shortcut"):
        assert np.array_equal(r[k], t[k])
    for k in ("signed", "energy", "raw", "means", "unordered"):
        assert not np.array_equal(r[k], t[k])


def test_blank_short_and_long_and_independent_responses():
    rng = np.random.default_rng(234)
    for m in range(13):
        v = rng.normal(size=(3, 1 << m, 3)).astype("f")
        w = rng.uniform(size=(3, m, 2))
        a, err = mixed(m, v, w)
        assert all(a[k].shape == (3, dim) for k, dim in STATS.items())
        assert err[:, :2].max() < 1e-12
        if m <= 3:
            assert np.array_equal(a["energy"], a["shortcut"])
        c, d = mixed(m, v[1:2], w[1:2])
        for k in a:
            assert_allclose(c[k], a[k][1:2], atol=1e-14)
        assert_allclose(d, err[1:2], atol=1e-14)


def test_scores_ignore_class_independent_offset():
    rng = np.random.default_rng(819)
    v = rng.normal(size=(12, 16, 3))
    assert_allclose(channels(v), channels(v + rng.normal(size=(12, 16, 1))), atol=1e-14)
