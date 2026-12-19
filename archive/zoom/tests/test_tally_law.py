from math import comb

import numpy as np
import pytest

from experiments.tally_audit import features, long, small

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


@pytest.mark.parametrize("seed", range(30))
def test_scan_and_gradient(seed):
    assert np.all(
        small(seed, (0.0, 0.01, 1.0, 10.0, 32.0)[seed // 6]) < [2e-3, 2e-3, 1e-3, 1e-3, 1e-20, 5e-3]
    )


@pytest.mark.parametrize("n", range(1, 10))
def test_count_formula(n):
    from src.tally_law import partitions

    k = np.arange(n + 1)
    counts = np.array([comb(n + j, 2 * j) for j in k])
    labels, c = features(n)
    assert np.array_equal(counts, np.bincount(c))
    assert np.unique(labels, axis=0).shape[0] == counts.sum()
    z = partitions(mx.zeros((1, n, 2)), mx.ones((1, n), mx.bool_))
    assert np.allclose(
        np.exp(np.array(z)[0]), np.bincount(np.minimum(3, c), minlength=4), atol=1e-7, rtol=1e-6
    )


@pytest.mark.parametrize("level", [-8.0, 0.0, 8.0])
def test_unbalanced_length(level):
    assert long(129, level, 1)["scaled"] < 1e-5


@pytest.mark.parametrize("n", range(1, 7))
def test_padding_does_not_change_gradient(n):
    from src.tally_law import partitions

    rng = np.random.default_rng(n)
    x = mx.array(rng.standard_normal((1, n + 3, 2)).astype("f"))

    def call(x):
        return mx.logsumexp(partitions(x, mx.arange(x.shape[1])[None, :] < n))

    z, g = mx.value_and_grad(call)(x)
    u, k = mx.value_and_grad(call)(x[:, :n])
    assert abs(float(z) - float(u)) < 3e-6
    assert np.allclose(np.asarray(g)[:, :n], np.asarray(k), rtol=5e-6, atol=5e-7)
    assert (np.asarray(g)[:, n:] == 0).all()


def test_shape_checks():
    from src.tally_law import losses, transfer

    x = mx.zeros((1, 6, 2))
    valid = mx.ones((1, 6), mx.bool_)
    with pytest.raises(ValueError):
        transfer(x[:, :0], valid[:, :0])
    with pytest.raises(ValueError):
        transfer(x, valid[:, :3])
    with pytest.raises(ValueError):
        losses(x, mx.ones((1, 3)), valid, x, mx.array([0]))
