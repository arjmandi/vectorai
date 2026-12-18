from collections import Counter

import numpy as np
import pytest

from src.poppy_field import (
    agreement,
    bins,
    coordinates,
    derivative,
    dice,
    equilibrium,
    expect,
    intervention,
    normalize,
    transition,
)


def test_overlaps_count_coordinates_and_repetitions_separately():
    g = np.random.default_rng(42)
    rows = [Counter(g.integers(0, 7, i % 13)) for i in range(40)]
    y = dice(rows)
    for i, r in enumerate(rows):
        for j, s in enumerate(rows):
            num = sum((r & s).values()) * 2
            assert y[i, j] == pytest.approx(num / max(1, sum(r.values()) + sum(s.values())))
    addresses = [
        (),
        ((0, 5), (100, 102)),
        ((3, 4), (5, 30), (101, 144)),
        ((3, 4), (4, 6)),
        ((20000000, 20000030),),
    ]
    sets = [{j for a, b in d for j in range(a, b)} for d in addresses]
    actual = coordinates(addresses)
    expected = dice([Counter(c) for c in sets])
    assert np.array_equal(actual, expected)
    assert not coordinates([(), ()]).any()
    a, b, k = agreement([["x", "y"], ["x", "x", "y"], ["x", "y"], [], []])
    assert a[0, 1] == 0.8 and b[0, 1] == 0 and b[0, 2] == 1
    assert b[3, 4] == 0 and b[3, 3] == 0
    assert k.tolist() == [2, 1, 2, 2, 2]
    with pytest.raises(ValueError):
        coordinates([((2, 6), (4, 8))])


def test_tilt_derivatives_and_bins_are_permutation_equivariant():
    rng = np.random.default_rng(42)
    for n in (1, 8, 17):
        mass = rng.uniform(0.25, 10, n)
        s = rng.uniform(0, 1, (n, n))
        y = rng.uniform(0, 1, (n, n))
        order = rng.permutation(n)
        assert np.allclose(intervention(mass, s, 0), normalize(mass))
        for t in (-4, 0, 4, 16):
            p = intervention(mass, s, t)
            h = 5e-4

            def f(a, tables=(mass, s, y)):
                x, r, v = tables
                return expect(intervention(x, r, a), v)

            j = derivative(p, s, y)
            assert np.allclose(j.slope, (f(t + h) - f(t - h)) / (2 * h), atol=2e-8)
            assert np.allclose(j.curvature, (f(t + h) - 2 * f(t) + f(t - h)) / h**2, atol=2e-8)
            w, a, b, d = bins(p, s, y, 0.5)
            assert np.allclose(w * a + (1 - w) * b, j.mean)
            assert np.allclose(
                d[(w > 1.0e-6) & (w < 1 - 1.0e-6)], (a - b)[(w > 1.0e-6) & (w < 1 - 1.0e-6)]
            )
            z = intervention(mass[order], s[order][:, order], t)
            assert np.allclose(z, p[order][:, order])
        same = np.ones((n, n))
        assert np.allclose(derivative(normalize(mass), same, y).slope, 0)


def test_closed_form_matches_iterates_even_with_disconnected_nodes():
    p = transition((np.array([[1, 1], [0, 0], [1, 0]]), np.array([[1, 0], [0, 0]])))
    assert p[1, 1] == 1 and p[-1, -1] == 1
    rng = np.random.default_rng(76)
    b = rng.normal(size=(len(p), 5))
    order = rng.permutation(len(p))
    for t in (0, 1, 4):
        x = equilibrium(p, b, t)
        u = b.copy()
        for _ in range(190):
            u = (b + t * p @ u) / (1 + t)
        assert np.allclose(u, x, atol=1.0e-12, rtol=0.0)
        assert np.allclose(x[order], equilibrium(p[order][:, order], b[order], t))
        assert np.allclose(x[:, 0], equilibrium(p, b[:, 0], t))
        assert np.allclose(x[[1, -1]], b[[1, -1]])
