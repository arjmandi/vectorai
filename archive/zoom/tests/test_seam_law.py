import math

import mpmath as mp
import numpy as np
import pytest
from sympy import Rational

from src.seam_exact import SHARE, brackets, certifies, nonnegative
from src.seam_law import interval, minimax_share, moments, optimum, risk, value_fit, worst_at


@pytest.mark.parametrize("r", [0.02, 0.2, 0.9, 1, 1.00001, 2.1, 4, 50])
@pytest.mark.parametrize("bound", [0.0, 0.2, 5.0])
def test_unconstrained(r, bound):
    y = np.array([3.2, -1.7])
    c = np.array([0.75, 2])
    z, t = optimum(y, r, c, bound)
    d = np.linalg.norm(y - c)
    candidates = [0, 1]
    a = 1 / r - 1
    for term in (a * d + abs(a) * bound, -a * d + abs(a) * bound):
        if term > t / r:
            candidates.append(1 - math.sqrt((t / r) / term))
    actual = worst_at(y, z, r, c, bound, candidates)
    assert np.isclose(max(actual), t, rtol=2e-10, atol=1e-14)
    grid = np.linspace(0, 1, 257)
    assert worst_at(y, z, r, c, bound, grid).max() <= t + 1e-12
    assert np.allclose(z - y, 0) or abs((z - y)[0] * (y - c)[1] - (z - y)[1] * (y - c)[0]) < 1e-10
    if r != 1:
        assert t > 0
        left, right = interval(d, r, bound, t * (1 - 1e-4))
        assert left > right
        for direction in ([1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]):
            other = z + np.array(direction) * 0.0001
            assert np.max(worst_at(y, other, r, c, bound, candidates)) >= t - 1e-14


@pytest.mark.parametrize("r", [0.01, 0.5, 1, 1.001, 9, 90])
def test_center(r):
    y = np.array([-2, 1.0])
    z, t = optimum(y, r, y, 2)
    assert np.array_equal(y, z)
    assert t == pytest.approx(2 * math.tanh(abs(math.log(r)) / 4))
    a = 1 / (1 + math.sqrt(1 / r))
    assert float(worst_at(y, z, r, y, 2, a)) == pytest.approx(t)
    _, t = optimum(y, r, y, 0.0)
    assert t == 0


def test_minimax_shift():
    z, t = optimum([1.0], 4, 0.0, 1)
    assert t == pytest.approx(1.5 / (math.sqrt(2) + 0.5) ** 2)
    assert z[0] == pytest.approx(1 - t)


def test_signs():
    s = SHARE
    assert nonnegative(0) and nonnegative(1) and not nonnegative(-1)
    assert nonnegative(s * (1 - s) * (s - Rational(1, 2)) ** 2)
    assert not nonnegative(-s * (1 - s) * (s - Rational(1, 2)) ** 2)
    assert not nonnegative((10**18 * s - 1) * (10**18 * s - 2))
    assert nonnegative((10**18 * s - 1) ** 2)
    assert not nonnegative(s * (2 * s - 1) * (1 - s) ** 3)
    assert not nonnegative(-s)


def test_bracket():
    assert brackets([1], [1], 4, [0], 1) == (666666, 666667)
    assert brackets([1], ["590635/1000000"], 4, [0], 1) == (409364, 409365)
    assert brackets([2, 4], [2, 4], 1, [1, 2], 20) == (0, 0)
    assert certifies([2], [2], "1/4", [1], 2, 1)
    assert not certifies([2], [2], "1/4", [1], 2, "0.999999999999999")
    assert not certifies([1], [1], 4, [1], 3, 0)
    with pytest.raises(ValueError):
        certifies([0.0], [0], 1, [0], 1, 1)


def test_shared_values():
    args = ([4, 1], [-3, 2], "2/3", [0, 0], 4)
    low, h = brackets(*args, 4)
    val = worst_at([4, 1], [-3, 2], 2 / 3, [0, 0], 4, np.linspace(0.0, 1.0, 10000))
    assert low * 1e-4 <= max(val) <= h * 1e-4


@pytest.mark.parametrize(
    "r", [1e-20, 1e-9, 1e-4, 0.35, 2 / 3, 0.8, 1 - 1e-10, 1, 1 + 1e-10, 1.8, 2, 2.05, 3, 2000, 1e20]
)
def test_integrals(r):
    a, d = moments(r)
    with mp.workdps(70):
        t = 1 / mp.mpf(r)
        for k, m in [(1, d), (2, a)]:
            true = mp.quad(
                lambda x, k=k: (1 - x) ** 2 / (1 + (t - 1) * x) ** k, [0, mp.mpf(".5"), 1]
            )
            assert float(m) == pytest.approx(float(true), rel=8e-13, abs=1e-36)


def test_evaluate():
    rng = np.random.default_rng(59)
    x = rng.normal(size=(8, 5))
    y = rng.normal(size=(8, 5))
    r = np.geomspace(0.04, 8, 8)
    c = rng.normal(size=(8, 5))
    shift = rng.normal(size=(8, 5))
    var = (shift**2).sum(1)
    s, w = np.polynomial.legendre.leggauss(80)
    value = np.zeros(8)
    for t, p in zip(0.5 * (s + 1), 0.5 * w, strict=True):
        h = r * (1 - t) / (r * (1 - t) + t)
        for u in (c - shift, c + shift):
            z = h[:, None] * (y - u) - (1 - t) * (x - u)
            value += 0.5 * p * (z * z).sum(1)
    assert np.allclose(value, risk(x, y, r, c, var), rtol=1e-11, atol=1e-14)


def test_expected_regression():
    rng = np.random.default_rng(16)
    h = rng.uniform(size=(10, 3))
    h = h / (h.sum(1, keepdims=True) + 0.3)
    b = rng.normal(size=(10, 5))
    y = rng.normal(size=(10, 5))
    c = rng.normal(size=(10, 5))
    u = rng.normal(size=(3, 5))
    r = rng.uniform(0.25, 2, size=10)
    ridge = 0.01
    fit = value_fit(h, b, y, r, c, u, ridge)
    frozen = value_fit(h, b, y, r, c, u, ridge, [0])

    def obj(v):
        return risk(y, b + h @ v, r, c).sum() + ridge * ((v - u) ** 2).sum()

    assert obj(fit) < obj(frozen) < obj(u)
    plain = np.linalg.solve(h.T @ h + ridge * np.eye(3), h.T @ (y - b) + ridge * u)
    assert np.allclose(frozen, plain)
    a, d = np.polynomial.legendre.leggauss(48)
    rows, targets = [], []
    for s, weight in zip((1 + a) * 0.5, d * 0.5, strict=True):
        alpha = (r * (1 - s) / (r * (1 - s) + s))[:, None]
        rows.append(np.sqrt(weight) * alpha * h)
        targets.append(np.sqrt(weight) * ((1 - s) * (y - c) - alpha * (b - c)))
    rows.append(np.sqrt(ridge) * np.eye(3))
    targets.append(np.sqrt(ridge) * u)
    alt = np.linalg.lstsq(np.vstack(rows), np.vstack(targets), rcond=None)[0]
    assert np.allclose(fit, alt, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("n,m", [(4, 2), (27, 1), (57, 13), (6, 6)])
def test_primal_dual(n, m):
    rng = np.random.default_rng(n)
    p = rng.dirichlet(np.ones(m + 1), size=n)[:, :m]
    law = minimax_share(p)
    assert law.lower == pytest.approx(law.relative, abs=1e-8)
    assert max(p.T @ law.dual) < 1e-8
    assert np.abs(law.dual).sum() <= 1 + 1e-8
    masses = p @ law.weights
    assert max(abs(np.log(masses))) == pytest.approx(law.log_error, abs=1e-8)
    assert max(abs((np.sqrt(masses) - 1) / (np.sqrt(masses) + 1))) == pytest.approx(
        law.error, abs=1e-8
    )
    if m > 1:
        assert minimax_share(p[:, : m - 1]).error >= law.error - 1e-8


def test_known_lp():
    law = minimax_share([[0.75], [0.25], [0.5]])
    assert np.allclose(law.weights, 4 / math.sqrt(3))
    assert law.relative == pytest.approx(0.5)
    assert law.log_error == pytest.approx(math.log(3) / 2)
    for p in ([], [[0]], [[0.1, -0.1]], [[2]], [[np.nan]]):
        with pytest.raises(ValueError):
            minimax_share(p)
