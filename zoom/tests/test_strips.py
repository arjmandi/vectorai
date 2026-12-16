from fractions import Fraction as Q

import numpy as np
import pytest

from src.native import extension
from src.scatter import gauss, gradient
from src.strips import solve
from src.strips_exact import Site, integrate


def expand(a):
    return np.r_[a[:0:-1], a]


@pytest.mark.parametrize(
    "shape", [(1, 1), (1, 300), (12, 128), (71, 103), (251, 199), (512, 513), (819, 51), (157, 97)]
)
@pytest.mark.parametrize("cut", [0, 5, 10000])
@pytest.mark.parametrize("direct", [True, False])
def test_convolution(shape, cut, direct):
    x, y = shape
    rng = np.random.default_rng(7441 + x + y)
    a = rng.normal(size=x) * 1e-14
    b = rng.normal(size=y) * 1e14
    width = min(cut, x + y - 2)
    got = extension("strips").convolve(a, b, width, direct)
    ref = np.convolve(expand(a), expand(b))[x + y - 2 : x + y - 1 + width]
    np.testing.assert_allclose(got, ref, atol=5e-12, rtol=3e-13)


@pytest.mark.parametrize("seed", range(19))
def test_direct_rational(seed):
    n = 2 + seed % 9
    rng = np.random.default_rng(75 + seed)
    keep = rng.integers(0, 6, n) / 5
    p = rng.integers(1, 8, n) / 8
    v = rng.integers(0, 8, (n, 2))
    skip = rng.integers(0, 8, n)
    mass = np.column_stack([p, 1 - p])
    fixed = rng.random(n) < 0.2
    sites = [
        Site(
            Q(int(round(q * 5)), 5),
            int(x),
            [(int(x), Q(1))]
            if known
            else [(int(a), Q(int(w * 8), 8)), (int(b), Q(1) - Q(int(w * 8), 8))],
        )
        for q, x, (a, b), w, known in zip(keep, skip, v, p, fixed, strict=True)
    ]
    exact = integrate(sites)
    actual = solve(keep, skip, v, mass, fixed)
    np.testing.assert_allclose(actual.prices, np.array(exact.prices, float), atol=2e-13, rtol=0.0)
    assert actual.integral == pytest.approx(float(exact.integral), abs=2e-13)
    for t in (Q(0), Q(1, 3), Q(1, 2), Q(1)):
        assert actual.value(float(t)) == pytest.approx(float(exact.at(t)), abs=2e-13)


@pytest.mark.parametrize("n", [1, 2, 7, 32, 64, 130, 259, 512, 1025])
@pytest.mark.parametrize("ties", [True, False])
def test_derivative(n, ties):
    rng = np.random.default_rng(67887)
    k = 3
    q = rng.uniform(0.0001, 0.65, n)
    p = rng.dirichlet([1.5] * k, n)
    v = rng.random((n, k)) * 3
    if ties:
        v = np.round(v, 1)
    prior = (p * v).sum(1)
    frozen = rng.random(n) < 0.13
    args = (q, prior, v, p, frozen)
    ref = solve(*args, direct=True)
    actual = solve(*args)
    assert np.min(actual.prices) > -1e-11
    np.testing.assert_allclose(ref.prices, actual.prices, atol=1e-11, rtol=0.0)
    assert actual.gain == pytest.approx(actual.prices.sum(), abs=1e-11)
    assert actual.info["degree"] <= n - np.sum(frozen)
    x, w = gauss((n + 1) // 2)
    e, g = gradient(*(a[None] for a in args), x)
    np.testing.assert_allclose(actual.value(x), e[0], atol=1e-11, rtol=0.0)
    np.testing.assert_allclose(actual.prices, w @ g[0], atol=1e-11, rtol=0.0)
    assert actual.integral == pytest.approx(float(w @ e[0]), abs=1e-11)
    np.testing.assert_array_equal(actual.prices[frozen], 0.0)


@pytest.mark.parametrize("n", [2, 64, 512, 2048, 8192])
def test_closed_form(n):
    q = np.full(n, 0.5)
    v = np.tile([0.0, 2.0], (n, 1))
    p = np.full_like(v, 0.5)
    result = solve(q, np.ones(n), v, p, np.zeros(n, bool))
    # No reviews gives 1 if any retained. Full reviews give 2 if
    # at least one of the retained scores is high.
    delta = 2 * (1 - 0.75**n) - (1 - 0.5**n)
    assert result.gain == pytest.approx(delta, abs=1e-11)
    np.testing.assert_allclose(result.prices, delta / n, atol=1e-12, rtol=0.0)
    if n >= 512:
        assert result.info["fast"] > 0
    for t in (0.0, 0.02, 0.5, 0.75, 1.0):
        value = 2 - (1 - 0.25 * t) ** n - (0.5 + 0.25 * t) ** n
        assert result.value(t) == pytest.approx(value, abs=2e-12)


def test_empty_and_bad():
    a = np.ones(6)
    b = a[:, None]
    fixed = np.ones(6, bool)
    empty = solve(0 * a, a, b, b, fixed)
    assert empty.integral == empty.value(0.5) == 0.0
    with pytest.raises(ValueError):
        empty.value(-1)
    for invalid in [
        (a * 1.1, a, b, b, fixed),
        (a, a, b, b[1:], fixed),
        (a, a, b, b, fixed.astype(float)),
        (a, a, b, b * 1.1, fixed),
        (a, a, b * np.nan, b, fixed),
    ]:
        with pytest.raises(ValueError):
            solve(*invalid)
