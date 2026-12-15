from itertools import product

import numpy as np
import pytest

from src.absence_stats import Panel, effects


def test_tied():
    a = np.array(
        [[[1, 0, 1, 1], [0, 0, 1, 1]], [[0, 1, 0, 0], [0, 0, 1, 0]], [[1, 0, 1, 1], [1, 0, 1, 1]]]
    )
    b = np.array([[[1, 0, 1, 1], [1, 0, 1, 1]], [[0, 0, 0, 1], [1, 0, 1, 1]]])
    x = Panel.build([a, b], [np.array([0, 2, 1]), np.array([1, 0])])
    points, sim = x.simulate(10000)
    assert x.largest == 2 and x.count == 3
    assert points[0, 2] == pytest.approx((1 + 2 / 3) / 2)
    assert points[1, 2] == pytest.approx((2 / 5 + 1) / 2)
    possible = set()
    for draws in product(range(3), repeat=3):
        w = np.bincount(draws, minlength=3)
        f1 = []
        for z, g in zip((a, b), ([0, 2, 1], [1, 0]), strict=True):
            table = (z * w[g, None, None]).sum(axis=0)
            f1.append(2 * table[:, 0] / np.maximum(1, table[:, 2] + table[:, 3]))
        possible.add(tuple(np.mean(f1, axis=0)))
    assert set(map(tuple, sim[:, :, 2])) == possible


def test_same():
    x = np.array([[[1, 0, 1, 1], [1, 0, 1, 1]]] * 128)
    rows = effects(["a", "b"], [("a", "b", True)], [x], [np.arange(len(x))], draws=100)
    assert all(
        r["statistics"] == 1 and r["adjusted_hi"] == 0 and r["adjusted_lo"] == 0 for r in rows
    )
