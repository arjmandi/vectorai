from math import comb

import numpy as np
import pytest

from src.race_jet import field, moments


@pytest.mark.parametrize("seed", range(56))
@pytest.mark.parametrize("tol", (0.1, 1e-4, 1e-8))
def test_bounds(seed, tol):
    m = seed % 5 + 1
    n = m + [0, 11, 101, 520, 1917, 8301, 24150][seed % 7]
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(2, n)) * (seed % 4)
    if (seed // 3) % 2:
        x[0, :m] -= 10
        x[1, :m] += 8
    costs = rng.integers(10, 700, x.shape, dtype="i")
    b = [1, 128, 512, 10000][(seed // 7) % 4]
    target = field(x, costs, m, b, 1e-12, "full")
    choice = moments(x, costs, m, b, tol)
    np.testing.assert_allclose(choice.probability, target.probability, rtol=tol + 2e-11)
    np.testing.assert_allclose(choice.gradient, target.gradient, atol=tol + 2e-11, rtol=0)
    direct = choice.degree >= 0
    assert np.array_equal(direct, choice.nodes == 0)
    assert (choice.error_bound[direct] <= tol / (2 * (m + 1))).all()
    # A decision certified by an odd order gives a true lower bound.
    assert (choice.probability[direct] <= target.probability[direct] * (1 + 3.0e-11)).all()
    assert (choice.jensen <= target.probability * (1 + 3.0e-11)).all()
    upper = choice.error_bound[direct] + 3e-11
    value = choice.probability[direct]
    assert (abs(value / target.probability[direct] - 1) <= upper).all()
    err = (
        choice.gradient[direct] * value[:, None] / target.probability[direct, None]
        - target.gradient[direct]
    )
    assert (abs(err) <= upper[:, None]).all()


@pytest.mark.parametrize("m", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("fixed", range(10))
def test_gradients(fixed, m):
    rng = np.random.default_rng(5914 + fixed + m)
    x = rng.normal(size=(3, 2048))
    costs = rng.integers(1, 4500, x.shape, dtype="i")

    def f(z):
        return moments(z, costs, m, 512, fixed=fixed)

    a = f(x)
    assert np.isfinite(a.gradient).all()
    np.testing.assert_allclose(a.gradient.sum(1), 0.0, atol=4e-12)
    dx = rng.normal(size=x.shape)
    eps = 1e-5
    fd = (np.log(f(x + eps * dx).probability) - np.log(f(x - eps * dx).probability)) / (2 * eps)
    np.testing.assert_allclose(fd, (a.gradient * dx).sum(1), atol=5e-8, rtol=1e-6)


@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("n", [1, 60, 1300, 100000])
def test_known_limit(m, n):
    x = np.zeros((1, n + m))
    w = np.ones_like(x, dtype="i")
    f = moments(x, w, m, 1e-4, 1e-7)
    np.testing.assert_allclose(f.probability, 1 / comb(n + m, m), rtol=1e-7)
    assert np.isfinite(f.gradient).all()
    if n >= 1300:
        assert f.degree[0] == 1
        np.testing.assert_allclose(f.gradient.sum(), 0.0, atol=1e-9)


def test_checks():
    z = np.ones((1, 4))
    c = z.astype("i")
    for k in (-1, 10, 1.3, True):
        with pytest.raises(ValueError):
            moments(z, c, 1, fixed=k)
    for k in (-1, 0, 6):
        with pytest.raises(ValueError):
            moments(z, c, k)
    for v in (np.nan, 1e90, 0):
        with pytest.raises(ValueError):
            moments(z, c, 1, patience=v)
    with pytest.raises(ValueError):
        moments(z + c, c * 0, 3)
