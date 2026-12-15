from itertools import product

import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import expm

from src.source_terms import diffuse
from src.term_curve import Curve, transfer


@pytest.mark.parametrize("seed,penalty", list(product(range(9), (0.25, 1.0, 5.0))))
def test_map(seed, penalty):
    rng = np.random.default_rng(seed)
    x = rng.random((13, 9))
    x[x < 0.73] = 0.0
    x[1] = x[3]
    x[:, 6] = 0.0
    q = rng.normal(size=(11, 9))
    q[2] = 0.0
    d = rng.normal(size=(13, 7))
    a = sparse.csr_matrix(x)
    f = Curve(a, d, sparse.csr_matrix(q), penalty)
    s = x.T @ x + np.eye(9) * penalty
    target = np.linalg.solve(s, x.T @ (d - d.mean(0)))
    eq = transfer(f.rates)
    np.testing.assert_allclose(f.table(eq), target, atol=1e-11)
    for t in (0.0, 0.1, 1.0, 4.0):
        h = transfer(f.rates, t)
        ref = (np.eye(9) - expm(-t * s)) @ target
        euler = transfer(f.rates, t, 128)
        exact = f.table(h)
        np.testing.assert_allclose(exact, ref, atol=1e-11)
        np.testing.assert_allclose(f.table(euler), diffuse(a, d, penalty, t, 128), atol=1e-11)
        np.testing.assert_allclose(f.score(h), q @ ref @ d.T, atol=1e-10)
        np.testing.assert_allclose(f.error(h, eq), np.linalg.norm(target - ref), atol=1e-11)
        np.testing.assert_allclose(
            f.error(euler, h), np.linalg.norm(f.table(euler) - ref), atol=1e-11
        )
        for k in (1, 8, 12):
            accepted = f.verify(euler, h, k)
            actual = np.sort(np.argsort(-f.score(euler), axis=1)[:, :k], axis=1)
            truth = np.sort(np.argsort(-f.score(h), axis=1)[:, :k], axis=1)
            np.testing.assert_array_equal(actual[accepted], truth[accepted])
            assert not accepted[2]


def test_charges():
    np.testing.assert_array_equal(transfer([1.0, 2.0, 3.0], 1 / 3, 1), [1.0 / 3] * 3)
    for r, t, n in (
        ([0.0], None, None),
        ([np.nan], 1.0, 10),
        ([2.0], 1.0, 1),
        ([2.0], -1.0, 2),
        ([2.0], None, 3),
    ):
        with pytest.raises(ValueError):
            transfer(r, t, n)
