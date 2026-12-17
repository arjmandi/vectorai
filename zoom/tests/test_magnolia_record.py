from types import SimpleNamespace

import numpy as np
import pytest

from src.magnolia_record import DIRECT, END, WIDTH, assemble, pack, schedule


def test_block_order():
    rng = np.random.default_rng(42)
    a = rng.uniform(size=(3, 8, 48, 7)).astype("f")
    b = rng.uniform(size=a.shape).astype("f")
    x = rng.normal(size=(3, 8, 512)).astype("f")
    z = assemble(a, b, x)
    assert z.shape == (3, 8, WIDTH)
    assert np.array_equal(z[:, :, :96].reshape(3, 8, 48, 2), a[..., :2])
    assert np.array_equal(z[:, :, DIRECT:END:2], a[..., 2] + a[..., 3])
    assert np.array_equal(z[:, :, END::3], b[..., 2])
    assert np.array_equal(z[:, :, END + 1 :: 3], b[..., 3])
    a[1, 1, 1, 0] = -1
    with pytest.raises(ValueError):
        assemble(a, b, x)


def test_preserve_permutation():
    calls = [
        SimpleNamespace(at=j, ids=list(range(9 - j)), left=j, right=j + 3, question=[j // 3 + 1, 1])
        for j in range(6)
    ]
    items = []
    for group in schedule(calls, limit=2):
        for c in group:
            y = np.full(2, -c.at, dtype="f")
            items.append((c.at, np.zeros((3, WIDTH), "e"), y, np.array(c.question)))
    keep = np.zeros((2, 3), "i")
    d = pack(calls, keep, items)
    assert d["full"].tolist() == np.repeat(-np.arange(6), 2).tolist()
    with pytest.raises(ValueError):
        pack(calls, keep, items[:-1])
