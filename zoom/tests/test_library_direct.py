import numpy as np
import pytest

from src.library_direct import Scalar, leaf_bound, retrieve


@pytest.mark.parametrize("scale", [-2.0, 0.0, 0.1, 1.0])
def test_maximum(scale):
    class Values:
        def get_leaf_values(self):
            return [1.0, 2.0, 3.0, 2.0, 5.0, 4.0]

        def get_tree_leaf_counts(self):
            return [2, 4]

        def get_scale_and_bias(self):
            return scale, 3

    best = max(scale * (a + b) + 3 for a in range(1, 3) for b in range(2, 6))
    result = leaf_bound(Values())
    assert best <= result <= best + 1.0e-8


@pytest.mark.parametrize("seed", range(125))
def test_scalar(seed):
    rng = np.random.default_rng(seed)
    n, b, m = 18, 7, 9
    p = rng.dirichlet(np.full(b, 0.17), size=n)
    if seed % 3 == 0:
        p[1] = 1 / b
        p[2] = np.eye(b)[2]
    v = -np.sort(-rng.integers(-10, 6, (n, b, m)), axis=2).astype("d")
    spec = Scalar(0.25 + seed % 3, None if seed % 3 == 0 else 0.5 - seed % 6)
    idx = np.broadcast_to(np.arange(m * b).reshape(1, b, m), v.shape)
    k = 1 + seed % m
    shift = spec.prior(p)
    full = spec.mapping(v) + shift[:, :, None]
    for mass in (None, 0.8, 1.0):
        opened = np.zeros((n, b), int)

        def local(t, rows, opened=opened):
            opened[rows, t] += 1
            return idx[rows, t], v[rows, t]

        a = retrieve(p, local, spec, 5.0, k, mass)
        np.testing.assert_array_equal(a.touched, opened)
        np.testing.assert_array_equal(a.opened, opened.sum(1))
        if mass is None:
            compare = full
        else:
            assert np.all((opened * p).sum(1) >= mass - 1.0e-12)
            compare = np.where(opened[:, :, None], full, -np.inf)
        y = compare.reshape(n, -1)
        ix = np.argsort(-y, kind="stable")[:, :k]
        np.testing.assert_array_equal(a.ids, ix)
        np.testing.assert_allclose(a.score, np.take_along_axis(y, ix, axis=1))


def test_invalid_bound():
    def local(t, rows):
        return np.zeros((1, 1), "i"), np.ones((1, 1))

    with pytest.raises(ValueError):
        retrieve([[1]], local, Scalar(), 0.9, 1)
    with pytest.raises(ValueError):
        Scalar(-1)
    with pytest.raises(ValueError):
        retrieve([[1]], local, Scalar(), 1, 1, 1.3)
