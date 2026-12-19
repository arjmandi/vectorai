import numpy as np
import pytest
from scipy.optimize import linprog

from src.level_batch import compile_field
from src.levels import audit, solve, utility

pytest.importorskip("pybind11")


def instance(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed * 3
    c = rng.uniform(0.25, 4, n)
    i = rng.integers(0, n, 5 * n)
    j = rng.integers(i + 1, np.minimum(i + 8, n) + 1)
    if seed % 3 == 0:
        i = np.r_[i, 0]
        j = np.r_[j, n]
    p = rng.random(len(i)) * rng.integers(0, 2, len(i))
    b = rng.uniform(-0.5, 0.1, n)
    return c, i, j, p, b


def lp(c, i, j, p, b, price):
    # Independent maximum-closure relaxation. Intersecting every feasible
    # fractional solution with a common uniform threshold proves integrality.
    n = len(c)
    edge = np.repeat(np.arange(len(i)), j - i)
    site = np.concatenate([np.arange(a, q) for a, q in zip(i, j, strict=True)])
    matrix = np.zeros((len(site), n + len(i)))
    matrix[np.arange(len(site)), site] = -1
    matrix[np.arange(len(site)), n + edge] = 1
    res = linprog(-np.r_[b - price * c, p], A_ub=matrix, b_ub=np.zeros(len(site)), bounds=(0, 1))
    assert res.success
    return -res.fun


@pytest.mark.parametrize("seed", range(30))
def test_native_matches_reference_and_lp(seed):
    c, i, j, p, b = instance(seed)
    a = np.stack([i, j], axis=-1)
    f = solve(c, a, p, b)
    for sep in (True, False):
        value, stats = compile_field(c, [0, len(c)], i, j, p, [0, len(i)], b, separate=sep)
        np.testing.assert_allclose(value, f.level, rtol=1.0e-10, atol=1.0e-11)
        assert np.all(stats >= 0)
        z = audit(value, c, a, p, b)
        assert z.residual < 1.0e-8
        if seed < 8:
            for t in [-0.5, 0.1, 0.75, 1.3]:
                obj = utility(value > t, a, p, b - t * c)
                assert abs(obj - lp(c, i, j, p, b, t)) < 1.0e-8


def test_disjoint_irregular_rows():
    c = [1.0, 2.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0]
    p, stats = compile_field(
        c,
        [0, 1, 3, 7, 8],
        [0, 0, 0, 1, 2],
        [1, 1, 2, 2, 4],
        [0.9, 0.1, 0.6, 0.4, 0.7],
        [0, 1, 2, 5, 5],
    )
    np.testing.assert_allclose(p, [0.9, 0.05, 0, 0.5, 0.5, 0.35, 0.35, 0])
    assert stats.shape == (4, 6)


@pytest.mark.parametrize(
    "change",
    [
        dict(cost=[1, 0]),
        dict(siteptr=[0, 1]),
        dict(siteptr=[0, 0, 2], edgeptr=[0, 0, 1]),
        dict(edgeptr=[0, 2]),
        dict(start=[-2]),
        dict(start=[2]),
        dict(end=[4]),
        dict(end=[1.0]),
        dict(mass=[np.inf]),
        dict(mass=[-1]),
        dict(unary=[0]),
        dict(tol=-0.01),
        dict(end=[2**32]),
    ],
)
def test_bad_batch(change):
    fields = dict(cost=[1, 2], siteptr=[0, 2], start=[0], end=[2], mass=[1], edgeptr=[0, 1])
    with pytest.raises(ValueError):
        compile_field(**{**fields, **change})
