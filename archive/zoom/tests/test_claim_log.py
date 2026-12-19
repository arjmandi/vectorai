from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from src.claim_log import diagnose, log_increments, price_knots
from src.claim_sheet import Topics


def exact_log(a):
    if not a:
        return -np.inf
    return float((Decimal(a.numerator) / Decimal(a.denominator)).ln())


@pytest.mark.parametrize("seed", range(124))
def test_exact_rational_increments_and_global_certificate(seed):
    rng = np.random.default_rng(seed + 143)
    n = 2 + seed % 8
    d = 1 + int(rng.integers(6))
    p = rng.integers(13 if seed % 4 == 0 else 0, 19, (n, d))
    q = rng.integers(p, 19)
    if seed % 13 == 0:
        p[::2] = 0
    h = np.array(list(product([False, True], repeat=n)))
    prev = np.column_stack([np.zeros(len(h), bool), h[:, :-1]])
    x = np.where(prev[:, :, None], q, p)
    f = np.where(h[:, :, None], x, 19 - x).prod(1, dtype=np.int64)
    for i in range(n):
        f[h[:, i]] += f[~h[:, i]]
    weights = rng.integers(0, 7, d)
    order = rng.permutation(n)
    c = rng.integers(1, 5, n)
    visible = np.argsort(order)[None, :] < np.arange(n + 1)[:, None]
    index = visible @ (1 << np.arange(n - 1, -1, -1))
    v = f[index]
    g = Topics(p / 19, q / 19, c)
    z, proof = diagnose(p / 19, q / 19, weights, c, order)
    val = g.value(h, weights)
    with localcontext() as ctx:
        ctx.prec = 75
        true = []
        for t in range(n):
            num = (v[t + 1] - v[t]) * weights
            den = v[-1] - v[0]
            true.append(
                exact_log(sum(Fraction(int(a), int(b)) for a, b in zip(num, den, strict=True) if b))
            )
    np.testing.assert_allclose(z[0], true, atol=2.0e-12, rtol=2.0e-12)
    gains = g.gains(visible)
    scale = np.where(g.full > 0, g.full, 1.0)
    np.testing.assert_allclose(np.exp(z[1]), np.diff((gains / scale) @ weights), atol=1.0e-11)
    ends, slopes = price_knots(z[0], c[order])
    assert ends[-1] == n and np.all(np.diff(ends) > 0)
    for t in np.r_[0.0, 1.0, np.exp(slopes)]:
        u = val[index] - t * (visible @ c)
        best = np.r_[0, ends][(np.exp(slopes) > t).sum()]
        assert u[best] >= max(u) - 1.0e-10
    if proof.proved:
        assert len(ends) == 1 or proof.mass < 1.0e-12
        if n > 1:
            assert np.all(val[1:-1] < proof.mass * (h[1:-1] @ c) / c.sum() + 1.0e-12)


@pytest.mark.parametrize("p,n", [(0.89, 8192), (0.01, 100000), (0.9999, 1024), (1.0e-225, 57)])
def test_extreme_underflow(p, n):
    x = np.full((n, 1), p)
    order = np.arange(n)
    z, d = diagnose(x, x, [1], np.ones(n, int), order)
    assert np.isfinite(z).all()
    # iid demands have increment p(1-p)^(n-k-1) / (1-(1-p)^n)
    expected = np.log(p) + (n - order - 1) * np.log1p(-p) - np.log(-np.expm1(n * np.log1p(-p)))
    np.testing.assert_allclose(z[0], expected, atol=1.0e-8, rtol=1.0e-10)
    if p > 0.1:
        assert d.proved


def test_reset_and_bad_orders():
    z, _ = log_increments([[0.0], [0.0]], [[0.8], [0.8]], [1.0], [1, 0])
    assert np.isneginf(z).all()
    for x in ([0.0, 1.0], [1, 1], [-1, 0], [1, 2**35]):
        with pytest.raises(ValueError):
            log_increments([[0.5], [0.5]], [[0.7], [0.7]], [1.0], x)
