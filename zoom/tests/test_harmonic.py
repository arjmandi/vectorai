from itertools import product
from math import comb

import numpy as np
import pytest

from src.brush import basis, gauss
from src.discount_curve import discounts
from src.flip_price import crossing
from src.harmonic import Curves, Prices, Sweep, basis_bound
from src.review_gradient import evaluate


def joint(p, a, b, check, k):
    n = len(p) - 1
    mass = p[:, None]
    for i in np.flatnonzero(check):
        table = np.tile(a, (n + 1, 1))
        table[i] = b
        mass = (mass[:, :, None] * table[:, None]).reshape(n + 1, -1)
    return (np.sort(mass[:-1], axis=0)[::-1][:k].sum(1) * discounts(k)[:n]).sum()


@pytest.mark.parametrize("seed", range(125))
def test_derivative_integral_and_curve_against_direct_enumeration(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 5
    k = 1 + seed % 7
    a, b = rng.integers(0, 4, (2, 1 + seed % 3)).astype(float)
    a[0] += 1
    b[-1] += 1
    a /= a.sum()
    b /= b.sum()
    p = rng.integers(0, 4, n + 1).astype(float)
    p[-1] += 1
    p /= p.sum()
    t = np.r_[0.0, rng.random(5), 0.5, 1.0]
    sets = np.array(list(product([False, True], repeat=n)))
    u = np.array([joint(p, a, b, s, k) for s in sets])
    dg = np.zeros((len(t), n))
    z = np.zeros(n)
    for i in range(n):
        low = sets[~sets[:, i]]
        gains = u[sets[:, i]] - u[~sets[:, i]]
        for x, change in zip(low, gains, strict=True):
            r = int(x.sum())
            dg[:, i] += t**r * (1 - t) ** (n - 1 - r) * change
            z[i] += change / (n * comb(n - 1, r))
    y = Prices(n, a, b, k=k)(p[None])
    v = Sweep(n, a, b, t, k)(p[None])
    curve = Curves(n, a, b, k)(p[None])
    gt, zt = curve.read(t)
    for actual, required in ((v[0], dg), (y[0], z), (gt[0], dg), (zt[0, -1], z)):
        np.testing.assert_allclose(actual, required, atol=2e-13, rtol=0)
    np.testing.assert_allclose(zt[:, 0], 0.0, atol=1e-14)
    scalar = np.array([((x ** sets.sum(1)) * ((1 - x) ** (n - sets.sum(1))) @ u) for x in t])
    np.testing.assert_allclose(zt[0].sum(1), scalar - u[0], atol=2e-13, rtol=0)


@pytest.mark.parametrize("seed", range(77))
def test_nonnegative_symmetry_degree_and_mass(seed):
    rng = np.random.default_rng(10853 + seed)
    n = (1, 3, 7, 9, 16, 30, 31, 32, 33, 63, 64)[seed % 11]
    k = 1 + seed % 14
    p = rng.dirichlet(np.full(n + 1, 0.12 + (seed % 5)), size=5)
    p[0] = 1 / (n + 1)
    p[1] = 0.0
    p[1, -1] = 1.0
    p[2] = 0.0
    p[2, 0] = 1.0
    p[3, :] = 1e-21
    p[3, 0] = p[3, 1] = 0.5
    p[3] /= p[3].sum()
    a, b = rng.dirichlet(np.ones(6), 2)
    if seed % 4 == 0:
        a = np.array([0.0, 0.5, 0.25, 0.25])
        b = np.array([0.1, 0.4, 0.5, 0.0])
    if seed % 4 == 1:
        a = np.array([0.0, 0.5, 0.5])
        b = np.array([1.0, 0.0, 0.0])
    if seed % 4 == 2:
        a = np.array([1.0, 1e-12, 1e-80])
        a /= a.sum()
        b = np.array([0.5, 0.3, 0.2])
    t = np.r_[0.0, rng.random(2), 0.5, 1.0]
    ref, grad = evaluate(p, a, b, np.repeat(t[:, None], n, 1), k)
    val = crossing(p, a, b, k)
    xp = Prices(n, a, b, k=k)
    weights = xp(p)
    g = Sweep(n, a, b, t, k)(p)
    model = Curves(n, a, b, k)(p)
    target = ref - ref[:, [0]]
    gt, zt = model.read(t)
    np.testing.assert_allclose(grad, g, atol=2e-12, rtol=0)
    np.testing.assert_allclose(g, gt, atol=2e-12, rtol=0)
    np.testing.assert_allclose(zt.sum(-1), target, atol=2e-12, rtol=0)
    np.testing.assert_allclose(zt[:, -1], val, atol=2e-12, rtol=0)
    np.testing.assert_allclose(weights, val, atol=2e-12, rtol=0)
    perm = rng.permutation(n)
    np.testing.assert_allclose(xp(p[:, np.r_[perm, n]]), weights[:, perm], atol=2e-12, rtol=0)
    for r in (1, 3, 6):
        est = Prices(n, a, b, r, k=k)
        assert np.max(np.abs(est(p) - weights) - est.radius(p)) < 2e-12


@pytest.mark.parametrize("count", range(1, 21))
def test_bound_on_random_control_points(count):
    rng = np.random.default_rng(513 + count)
    m = 40
    t, w = gauss(count)
    error = basis_bound(m, count)
    for d in range(m):
        a = rng.random((8, d + 1))
        approx = a @ basis(t, d + 1).T @ w
        assert np.max(abs(a.mean(1) - approx)) <= error[d] + 1e-13
    assert (error[: count * 2] == 0.0).all()
    assert np.all(np.diff(error) >= 0.0)


@pytest.mark.parametrize(
    "m,a,b,x,w",
    [
        (0, [1.0], [1.0], [1], None),
        (65, [1.0], [1.0], [1], None),
        (3, [0.9], [1.0], [1], None),
        (3, [0.5, 0.5], [1.0], [1], None),
        (3, [1.0], [1.0], [], None),
        (3, [1.0], [1.0], [1.1], None),
        (3, [1.0], [1.0], [0.5], [1.1]),
        (3, [1.0], [1.0], [0.5], [np.nan]),
        (3, [1.0], [1.0], [0.5], []),
        (3, [1.0], [1.0], [0.5], [0.5, 0.5]),
        (3, [1.0], [np.nan], [0.5], None),
        (2, [0.0, 1.0], [-1.0, 2.0], [1], None),
    ],
)
def test_bad_calls(m, a, b, x, w):
    with pytest.raises(ValueError):
        Sweep(m, a, b, x, weights=w)
