import numpy as np
import pytest

from src.twins_means import Average, Panel, train_panels
from src.vertex_data import D


def test_bank():
    a = Average()
    x = np.zeros((4, D), "f")
    x[0, 0] = 1
    x[2, 1] = 1
    z = np.array([9, 9, 10, 9])
    a.add(z, x, 1.0)
    a.add(z[-1:], x[:1], 0.5)
    y = a.value()
    assert y.dtype == np.float16 and y[9, 0] == np.float16(1.5 / 3.5) and y[10, 1] == 1
    np.testing.assert_array_equal(y[1], (a.total.sum(0) / 4.5).astype("e"))
    with pytest.raises(ValueError):
        a.add(np.array([-1]), x[:1], 1)


@pytest.mark.parametrize("books", [(1, 1), (), (1, 16), (15, 39)])
def test_split(books):
    with pytest.raises(ValueError):
        train_panels(books)


def test_packed():
    rng = np.random.default_rng(1168)
    p = np.r_[0, np.cumsum(rng.integers(3, 301, 100))]
    x = rng.integers(1001, 5000, p[-1], dtype=np.uint16)
    y = rng.random((len(x), D)).astype("e")
    d = Panel(x, y, p)
    order = rng.integers(0, 100, 1000)
    sample = d.batches(order, 1000, rng)
    np.testing.assert_array_equal(np.sort(np.concatenate(sample)), np.sort(order))
    for k in sample:
        z, v, m = d.get(k)
        assert z.size <= 1000 and not z[~m].any()
        for i, j in enumerate(k):
            np.testing.assert_array_equal(z[i, m[i]], x[p[j] : p[j + 1]])
            np.testing.assert_array_equal(v[i, m[i]], y[p[j] : p[j + 1]])
    with pytest.raises(ValueError):
        d.get(np.array([-1]))
