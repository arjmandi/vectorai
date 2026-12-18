import numpy as np
import pytest

from src.almond_fit import batch, example, indices, schedule
from src.almond_labels import labels
from src.almond_reference import oracle
from tests.test_almond import annotation, fake


def pack():
    x = fake()
    y = labels(x, [annotation("q", [(2, 3), (3, 4)]), annotation("p", [], idx=-1)])
    e = example(x, y, np.array([0, 2, 3]), 0)
    assert example(x, y, np.array([0, 2, 3]), 1) is None
    d = example(
        x,
        dict(flag=np.zeros((2, 3), "i"), span=np.empty((0, 4), "i"), tag=np.zeros((2, 3), "i")),
        np.zeros(3, "i"),
        0,
    )
    return [e, d]


def test_empty_distractors_and_overlap():
    d = pack()
    e = d[0]
    assert e.ids.shape == (4, 8) and e.count[0, 6, 0] == e.count[1, 3, 1] == 2
    assert e.count[0, 3, 0] == 1
    assert (e.local == e.pool).all() and e.local.sum() == 6
    x, (local, pool, count) = batch(d, [0, 1])
    assert x[0].shape == (8, 8) and count.shape == (2, 4, 8, 2)
    assert local[0].sum() == 6 and pool[1].sum() == 0
    assert [len(v) for v in schedule(d * 8, 0)] == [6, 6, 4]


def test_label_blind_diagnostic():
    flag = np.zeros((17, 3), "i")
    flag[3, 1] = 1
    flag[13, 1:] = 1
    assert list(indices(2, 17, flag, True)) == [2, 3, 4, 13]
    assert list(indices(2, 17, flag, False)) == [2, 3, 4, 5]
    flag[13, 1:] = 0
    assert list(indices(2, 17, flag, True)) == [2, 3, 4, 5]


def test_exposure_identity():
    z = np.zeros((1, 2, 3, 2))
    t = np.zeros_like(z, bool)
    c = np.zeros_like(z)
    c[0, 0, 1:] = 1
    t[0, 0, 1] = True
    a, _ = oracle(z, t, t, c)
    c[0, :, 1] = 2
    t[0, 1, 1] = True
    b, _ = oracle(z, t, t, c)
    assert np.isclose(2 * a[2] - a[0], 2 * b[2] - b[0])
    assert np.isclose(2 * b[1] - b[0], np.log(4))


def test_device_gradients():
    mx = pytest.importorskip("mlx.core")
    from src.almond_net import losses

    d = pack()
    _, y = batch(d, [0, 1])
    z = np.random.default_rng(42).normal(size=y[2].shape).astype("f")
    loss, grad = oracle(z, *y)
    args = tuple(map(mx.array, y))
    actual = losses(mx.array(z), *args)
    assert np.allclose(np.asarray(actual), loss, atol=2e-6)
    for k in range(3):
        g = mx.grad(lambda x, k=k: losses(x, *args)[k].mean())(mx.array(z))
        assert np.allclose(np.asarray(g), grad[k], atol=2e-6)
        assert np.allclose(grad[k].sum(2), 0)
