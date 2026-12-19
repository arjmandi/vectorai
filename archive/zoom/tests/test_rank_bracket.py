import numpy as np
import pytest

from src.flip_price import crossing
from src.rank_bracket import SPLITS, bracket
from src.review_gradient import diagonal


@pytest.mark.parametrize("seed", range(125))
def test_enclosures_across_laws_and_degrees(seed):
    g = np.random.default_rng(seed)
    m = seed % 40 + 1
    k = 1 + int(g.integers(32))
    bins = int(g.integers(1, 11))
    if seed % 3 == 0:
        a, b = g.dirichlet(np.full(bins, 0.1), size=(2, 2, m))
        p = g.dirichlet(np.full(m + 1, 0.25), size=2)
    else:
        a, b = g.integers(0, 4, (2, 2, m, bins)).astype(float)
        a[:, :, 0] += 1
        b[:, :, -1] += 1
        a /= a.sum(2, keepdims=True)
        b /= b.sum(2, keepdims=True)
        p = g.integers(0, 3, size=(2, m + 1)).astype(float)
        p[:, -1] += 1
        p /= p.sum(1, keepdims=True)
    ref = diagonal(p, a, b, k=k)
    lo, hi, cells = bracket(p, a, b, 0, k=k, pad=0.0)
    assert (cells <= m * (bins + 1)).all()
    np.testing.assert_allclose(lo, ref, rtol=0.0, atol=2.0e-12)
    np.testing.assert_allclose(hi, ref, rtol=0.0, atol=2.0e-12)
    for rule in SPLITS:
        for n in (1, 5, 21, 128):
            lower, upper, s = bracket(p, a, b, n, rule, k, pad=0.0)
            assert (s <= n).all()
            assert np.max(ref - upper) < 2.0e-12 and np.max(lower - ref) < 2.0e-12


@pytest.mark.parametrize("m", [1, 2, 7, 10, 16, 32, 63, 94, 152, 160])
@pytest.mark.parametrize("rule", SPLITS)
def test_large_and_tiny_ratios(m, rule):
    p = np.full((3, m + 1), 1.0 / (m + 1))
    p[1] = 0.0
    p[1, -1] = 1.0
    p[2] = np.random.default_rng(128 * m).dirichlet(np.ones(m + 1))
    a = np.array([1.0e-19, 0.75, 0.25, 0.0])
    b = np.array([0.3, 0.25, 0.05, 0.4])
    ref = crossing(p, a, b)
    lower, upper, n = bracket(p, a, b, 0, rule, pad=0.0)
    np.testing.assert_allclose(lower, ref, rtol=0.0, atol=2.0e-12)
    np.testing.assert_allclose(upper, ref, rtol=0.0, atol=2.0e-12)
    assert n[1] == 0
    lo, hi, h = bracket(p, a, b, 3, rule)
    assert (h <= 3).all()
    assert np.max(ref - hi) < 1.0e-12 and np.max(lo - ref) < 1.0e-12


@pytest.mark.parametrize(
    "kwargs", [dict(method="other"), dict(bins=-1), dict(bins=True), dict(k=0), dict(pad=-1.0e-12)]
)
def test_bad_bins(kwargs):
    with pytest.raises(ValueError):
        bracket([[0.3, 0.6, 0.1]], [1.0], [1.0], **{"bins": 8, **kwargs})
