import numpy as np
import pytest
from scipy.optimize import lsq_linear

from src.tangent import Memory, response
from src.tangent_pin import Constrained, normalized, pin, positive
from src.tangent_remove import survey


def example(seed, n=210):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(61, 6))
    m = Memory(rng.normal(size=(n, 6)), np.zeros(n), rng.normal(size=(n, 8)))
    return q, m


@pytest.mark.parametrize("queries", [1, 2, 7, 15])
@pytest.mark.parametrize("repeat", [False, True])
@pytest.mark.parametrize("n", [20, 210])
def test_constructive_interpolation(queries, repeat, n):
    q, m = example(queries + 31, n)
    probes = q[:queries].copy()
    if repeat:
        probes[0] = 0
        if queries > 2:
            probes[-1] = probes[1]
    result = pin(probes, m)
    assert len(result.indices) <= min(n, 2 * len(result.mat)) <= min(n, 4 * queries)
    assert result.mass_error < 1e-8 and result.value_error < 1e-9
    assert len(set(result.indices)) == len(result.indices)
    np.testing.assert_array_equal(result.exact.k, m.k[result.indices])
    full = response(probes, m)
    fit = Constrained(result, q, response(q, m))
    corrected, bad = fit.fit(0.01)
    assert not bad
    for reader in [result.exact, corrected]:
        for y, z in zip(full.as_tuple(), response(probes, reader).as_tuple(), strict=True):
            np.testing.assert_allclose(y, z, atol=5.0e-9, rtol=5.0e-9)
    loss = lambda x: np.sum((response(q, x).y - response(q, m).y) ** 2)  # noqa: E731
    assert loss(corrected) <= loss(result.exact) + 1e-8


def test_identical_key():
    q, m = example(31)
    m = Memory(np.zeros_like(m.k), m.b, m.v)
    result = pin(q, m)
    assert len(result.mat) == 1 and len(result.indices) <= 2
    np.testing.assert_allclose(response(q, m).y, response(q, result.exact).y, atol=1.0e-12)


@pytest.mark.parametrize("n", [2, 9, 101, 250])
def test_cholesky_vs_augmented_bounded_fit(n):
    rng = np.random.default_rng(42)
    x = rng.lognormal(size=(213, n))
    a = positive(x)
    ridge = np.sqrt(0.001 * np.sum(x * x) / n)
    aug = np.vstack((x, ridge * np.eye(n)))
    b = np.r_[np.ones(len(x)), np.full(n, ridge / n)]
    expected = lsq_linear(aug, b, bounds=(0.001 / n, np.inf), method="bvls", tol=1.0e-12).x
    np.testing.assert_allclose(a, expected, rtol=1.0e-8, atol=1.0e-12)


def test_progressive_support():
    q, m = example(11)
    data = survey(q, m)
    r = normalized(data, m, (8, 12, 16, 27), 4)
    for n, z in r.items():
        assert len(z.k) == n
        assert np.all(z.v == 0)
        np.testing.assert_allclose(np.exp(z.b).sum(), len(m.k))
        assert np.unique(z.k, axis=0).shape == z.k.shape
        np.testing.assert_array_equal(r[27].k[:n], z.k)
    with pytest.raises(ValueError):
        normalized(data, m, (16, 8), 8)
    with pytest.raises(ValueError):
        positive(np.ones((4, 4)), 0)
