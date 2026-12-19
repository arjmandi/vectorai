from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from src.graft_grade import CONTROLS, ceiling, fixed, intervals


def slow(q, w, b):
    best = 0
    for i, j in product(range(len(q)), repeat=2):
        if w[i] > b:
            continue
        if w[j] <= b:
            amt = 0.0
        else:
            amt = (b - w[i]) / (w[j] - w[i])
        x, y = q[i] * (1 - amt) + q[j] * amt
        best = max(best, x / y)
    return best


@pytest.mark.parametrize("seed", range(9))
def test_hull(seed):
    rng = np.random.default_rng(seed)
    q = rng.integers(1, 20, (80, 8, 2))
    w = rng.integers(1, 5, (80, 8))
    cap = w.min(1) + rng.random(80) * 4
    first, i, j, z = fixed(q, w, cap)
    for k, target in enumerate(first):
        assert target == pytest.approx(slow(q[k], w[k], cap[k]))
        assert (1 - z[k]) * w[k, i[k]] + z[k] * w[k, j[k]] <= cap[k] + 1e-8
        counts = q[k, i[k]] * (1 - z[k]) + q[k, j[k]] * z[k]
        assert target == pytest.approx(counts[0] / counts[1])
    with pytest.raises(ValueError):
        fixed(q, w, cap * 0)


def test_paired():
    a = np.array([[1, 2], [0, 2], [2, 4], [1, 2]])
    b = np.array([[1, 2], [2, 2], [2, 3], [0, 2]])
    readers = {k: a for k in CONTROLS}
    out = intervals(
        np.array([1, 1, 1, 1]),
        np.stack((a, b), 1),
        np.tile([1, 3], (4, 1)),
        np.array([2] * 4),
        dict(readers, discount=b),
        500,
    )
    for row in out:
        y = (4 + 5) / (10 + 9) if row["comparison"] == "fixed" else 4 / 10
        assert row["effect"] == pytest.approx(5 / 9 - y)
        assert row["effect"] == row["sim_hi"] == row["lo"]


def test_ceiling():
    a = np.array([[1, 2], [0, 2], [2, 4], [1, 2]])
    b = np.array([[1, 2], [2, 2], [2, 3], [0, 2]])
    v = ceiling(a, b, np.array([1, 3, 2, 1]), 4)
    assert Fraction(v["num"], v["den"]) == Fraction(12, 19)
    v = ceiling(a, b, np.array([1, 3, 2, 1]), 0)
    assert Fraction(v["num"], v["den"]) == Fraction(4, 10)
