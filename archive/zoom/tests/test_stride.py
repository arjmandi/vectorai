from fractions import Fraction as F

import numpy as np
import pytest

from src.feather import solve
from src.native import extension

op = extension("stride")
eps = np.array([1.0, 0.1, 0.001, 1e-8, 1e-12, 1e-18])


def rational(data):
    """Ordinary tridiagonal elimination, exact rationals with no reparametrization."""
    m, c, u = zip(*([F(float(a)) for a in row] for row in data), strict=True)
    b = [m[i] + c[i] + c[i - 1] for i in range(len(data))]
    v = [x * y for x, y in zip(m, u, strict=True)]
    assert c[-1] == 0
    for i in range(1, len(data)):
        f = c[i - 1] / b[i - 1]
        b[i] -= f * c[i - 1]
        v[i] += f * v[i - 1]
    v[-1] /= b[-1]
    for i in range(len(data) - 2, -1, -1):
        v[i] = (v[i] + c[i] * v[i + 1]) / b[i]
    return v


def assert_certified(data, probes):
    truth = rational(data)
    n = len(truth)
    for targets, fixed in ((eps, False), (np.arange(n + 1, dtype=float), True)):
        a = op.stored(data, probes, targets, n, fixed)
        assert np.all(np.diff(a[:, :, 0], axis=1) >= 0)
        assert np.all(np.diff(a[:, :, 1], axis=1) <= 0)
        assert np.all(np.diff(a[:, :, 4], axis=1) >= 0)
        for i, k in enumerate(probes):
            for target, (lo, hi, mid, err, count, r, status) in zip(targets, a[i], strict=True):
                assert F(lo) <= truth[k] <= F(hi)
                assert abs(truth[k] - F(mid)) <= F(err)
                assert F(err) >= max(F(hi) - F(mid), F(mid) - F(lo))
                assert count == 1 + min(k, r) + min(n - 1 - k, r)
                assert status == int((r >= target) if fixed else (err <= target))
        if not fixed:
            assert not a[:, -1, -1].any()
        assert np.array_equal(a[0], a[-1])


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("n", [1, 2, 3, 7, 8, 19, 32])
def test_enclosure(mode, n):
    ids = np.arange(n)
    data = op.sample(n, mode, ids)
    probes = np.r_[ids, 0]
    assert_certified(data, probes)
    np.testing.assert_array_equal(
        op.generated(n, mode, probes, eps, n, False), op.stored(data, probes, eps, n, False)
    )


@pytest.mark.parametrize("n", [1, 2, 5, 11, 17, 30])
def test_extremes(n):
    rng = np.random.default_rng(n)
    x = rng.uniform(-1, 1, (n, 3))
    x[:, :2] = 2 ** (x[:, :2] * 35 + 5)
    x[-1, 1] = 0.0
    x[0, 0] = 2**-30
    x[::4, 2] = -1.0
    x[1::4, 2] = 1.0
    x[3::5, 1] = 0
    x[2::5, 0] = 2**40
    assert_certified(x, np.r_[np.arange(n), 0])


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("n", [2, 3, 17, 24, 65, 521, 1032])
def test_every_position(mode, n):
    ids = np.arange(n)
    m, c, u = op.sample(n, mode, ids)[None, :, :, None].transpose(2, 0, 1, 3)
    y = solve(m, c, u[..., None]).ravel()
    for r in [1, 2, 7, 16, n - 1, n + 1]:
        out = op.whole(n, mode, r, np.r_[0, ids, n - 1])
        assert out["recovered"] == n
        assert out["retained"] == 1 + (n + r - 2) // r
        assert out["bytes"] >= 8 * (4 * out["retained"] + n + 2 + 5 * (r + 1))
        np.testing.assert_allclose(out["sample"], np.r_[y[0], y, y[-1]], atol=2e-12, rtol=0.0)
        v = out["sample"][1:-1]
        at = np.unique(np.r_[ids[::r], n - 1])
        gap = abs(np.interp(ids, at, v[at]) - v)
        assert abs(out["coarse_mean"] - gap.mean()) < 1e-12
        assert abs(out["coarse_rms"] - np.sqrt(np.mean(gap**2))) < 1e-12
        assert abs(out["coarse_max"] - gap.max()) < 1e-12
        e = c.ravel()[:-1] * (v[:-1] - v[1:])
        res = m.ravel() * (v - u.ravel()) - np.r_[0.0, e] + np.r_[e, 0.0]
        error = abs(res) / m.ravel()
        assert out["bound"] == error.max()
        assert out["endpoint"] == error[at].max()


def test_completion_and_isolation():
    cells = np.array([[1.0, 2.0, 0.0], [8.0, 32.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.75]])
    ids = np.array([1, 3])
    a = op.stored(cells, ids, eps, 0, False)
    assert a[1, 3, -1] and not a[0, 3, -1]
    assert a[1, 3, 0] <= 0.75 <= a[1, 3, 1]
    for s in (-1.0, 1.0):
        cells[[0, 2], -1] = s
        truth = rational(cells)
        for k, r in zip(ids, a, strict=True):
            assert F(r[0, 0]) <= truth[k] <= F(r[0, 1])


def test_reject():
    x = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    ids = np.arange(2)
    for bad in [2 * x[:, 2] + 2, np.array([-np.inf, 0.0]), np.full(2, np.nan)]:
        with pytest.raises(ValueError):
            op.stored(np.c_[x[:, :2], bad], ids, eps, 1, False)
    for bad in [
        eps[::-1].copy(),
        np.array([]),
        np.array([0.5, 0.5]),
        np.array([0.0]),
        np.array([np.nan]),
    ]:
        with pytest.raises(ValueError):
            op.stored(x, ids, bad, 2, False)
    with pytest.raises(ValueError):
        op.stored(x * 0, ids, eps, 2, False)
    with pytest.raises(ValueError):
        op.sample(2, 4, ids)
    with pytest.raises(ValueError):
        op.whole(2, 1, 1, ids[::-1].copy())
    with pytest.raises(ValueError):
        op.generated(1, 1, ids, eps, 1, False)
