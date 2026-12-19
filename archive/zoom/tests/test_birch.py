from types import SimpleNamespace

import numpy as np
import pytest

from src.birch import BASE, METHODS, SHAPES, Count


@pytest.mark.parametrize("name", METHODS)
def test_shape(name):
    x = SHAPES[name]
    n = np.array([0, 5, 49, 116, 512], dtype="i2")
    d, h, depth = x.hidden, x.inner, x.depth
    expect = []
    for q in n.tolist():
        total = q * d * x.project + q * d * 2
        for _ in range(depth):
            total += q * d * (3 * d) + q * (2 * q * d) + q * d * d + q * d * h + q * h * d
        expect.append(total)
    assert np.array_equal(x.work(n), expect)
    assert x.work(n).dtype == np.int64
    with pytest.raises(ValueError):
        x.work(np.array([513]))
    with pytest.raises(ValueError):
        x.work(np.array([1.5]))


def test_compare():
    assert len(SHAPES) == len(METHODS) == 13 and set(METHODS) == set(SHAPES)
    for i in (4, 6, 8):
        assert SHAPES[f"plain{i}"] == SHAPES[f"dynamics{i}"]
    assert SHAPES["mr6"] == SHAPES["plain6"]
    assert SHAPES["mr2"] == SHAPES["tiny"]


def test_count():
    x = SHAPES[BASE]
    model = SimpleNamespace(name="reader", pad=0, t=None, predict=lambda a, b: a - b)
    v = Count(model, x)
    for m, n in ((2, 32), (1, 40)):
        q = np.zeros((m, n), "i4")
        assert np.array_equal(v.predict(q, q), q)
    work = np.array([[[20, 1], [28, 1], [39, 1]]])
    stats = dict(pairs=3, tokens=87, padded=104, batches=2, calls=3, split=0)
    z = v.usage(work, stats)
    assert z["issued"] == 2 * x.work(32) + x.work(40)
    assert z["macs"] == x.work(20) + x.work(28) + x.work(39)
    with pytest.raises(ValueError):
        v.usage(work, dict(stats, split=1))
