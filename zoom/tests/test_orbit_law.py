import numpy as np
import pytest

from src.orbit_law import Drop, Family, augmented, dot, omega, rate, rotate, system


def normal(seed):
    rng = np.random.default_rng(seed)
    n, m, d = (int(rng.integers(1, hi)) for hi in (50, 42, 10))
    return rng.normal(size=(4, n, 2 * d)), rng.normal(size=(4, m, 2 * d)), rng.normal(size=(4, m))


@pytest.mark.parametrize("seed", range(12))
def test_flow(seed):
    q, k, _ = normal(seed)
    p = np.linspace(1, 20011, q.shape[1])
    y = rotate(q, p)
    np.testing.assert_allclose(rotate(y, 3.25), rotate(q, p + 3.25), atol=1e-10)
    np.testing.assert_allclose(rotate(y, -p), q, atol=1e-10)
    np.testing.assert_allclose(dot(y, y), dot(q, q), atol=1e-10)
    np.testing.assert_allclose(dot(y, rate(y)), 0, atol=1e-12)
    eps = 2e-5
    slope = (rotate(y, eps) - rotate(y, -eps)) / (2 * eps)
    np.testing.assert_allclose(slope, rate(y), atol=5e-10)
    for x in (q, k):
        a = x.copy()
        a[..., 0] = 1
        a[..., x.shape[-1] // 2] = 0
        np.testing.assert_allclose(rotate(a, np.pi / 2)[..., 0], 0, atol=1e-14)
        np.testing.assert_allclose(rotate(a, np.pi / 2)[..., x.shape[-1] // 2], 1)


def check(q, k, beta, d, fixed=False):
    a, b = d.a[:, None], d.b[:, None]
    r = np.sqrt(q.shape[-1])
    x, y = augmented(q, 1), augmented(k / r, beta)
    errors = dot(x, a) * dot(y, b).swapaxes(1, 2)
    truth = x @ y.swapaxes(1, 2)
    pred = d.project(fixed)
    actual = pred.queries(q) @ pred.keys(k, beta).swapaxes(1, 2) / r
    np.testing.assert_allclose(actual, truth - errors, atol=1e-10)
    if fixed:
        assert np.array_equal(pred.keys(k), k)
    return truth - actual


@pytest.mark.parametrize("seed", range(22))
def test_optimum(seed):
    q, k, beta = normal(seed)
    step = 0.62 if seed % 2 else 0
    x, y = system(q, k, beta, step)
    f = Family.from_moments(x, y)
    first = f.ordinary()
    second = f.compensate(first)
    last, eig = f.paired()
    sv = np.linalg.svd(
        np.linalg.cholesky(f.x).swapaxes(1, 2) @ np.linalg.cholesky(f.y),
        compute_uv=False,
    )
    np.testing.assert_allclose(sv[:, -1] ** 2, eig, atol=1e-12)
    np.testing.assert_allclose(f.cost(last), eig, atol=1e-12)
    assert np.all(f.cost(first) + 1e-10 >= f.cost(second))
    assert np.all(f.cost(second) + 1e-10 >= f.cost(last))
    np.testing.assert_array_equal(first.project(True).queries(q), q)
    np.testing.assert_allclose(
        first.project(True).keys(k, beta), second.project(True).keys(k, beta)
    )
    for j, v in enumerate([first, second, last]):
        err = check(q, k, beta, v, j < 2)
        eps = 5e-5
        high = check(rotate(q, eps), k, beta, v, j < 2)
        low = check(rotate(q, -eps), k, beta, v, j < 2)
        change = step * (high - low) / (2 * eps)
        loss = err.var(axis=2).mean(axis=1) + change.var(axis=2).mean(axis=1)
        np.testing.assert_allclose(loss, v.cost(x, y), atol=1e-8, rtol=1e-7)
        assert np.all(loss <= f.cost(v) + 1e-8)


@pytest.mark.parametrize("c", [0.0, 1.0, 1.2, -2.0, -0.2, 0.249999, 0.25, 1e-13])
def test_both_charts(c):
    q, k, beta = normal(43)
    a, b = np.zeros((4, q.shape[2] + 1)), np.zeros((4, q.shape[2] + 1))
    a[:, -1], b[:, -1] = -1, c - 1
    a[:, 0], b[:, 0] = 1, c
    a[:, 2], b[:, 3] = 33, -0.07
    check(q, k, beta, Drop(a, b), False)
    check(q, k, beta, Drop(a, b), True)
    check(q, k, beta, Drop(5 * b, a / 5), False)
    if c == 1:
        with pytest.raises(ValueError):
            Drop(b, a).project(True)


def test_controlled_zero():
    q, k, beta = normal(23)
    q = np.zeros_like(q)
    f = Family.from_moments(*system(q, k, beta, 0))
    with pytest.raises(ValueError):
        f.ordinary()
    check(q, k, beta, f.paired()[0])
    for width in (-2, 0, 3):
        with pytest.raises(ValueError):
            omega(width)
    with pytest.raises(ValueError):
        system(q, k, beta, -1.0)
    with pytest.raises(ValueError):
        system(q, k, beta.T, 1.0)
    with pytest.raises(ValueError):
        Drop(np.zeros((1, 2)), np.zeros((1, 2)))
    with pytest.raises(ValueError):
        Family.from_moments(*system(q, k, beta, 0), ridge=0.0)
