from dataclasses import replace

import numpy as np
import pytest

from src.tulip_forecast import STEPS, indices, readings
from src.tulip_model import Schedule


def test_finer_knots_cannot_enter_coarse_values():
    q = np.zeros((5, 7), "i")
    q[:, 4] = 30
    q[:, 5] = [0, 8, 16, 24, 30]
    q[:, 6] = [0, 2, 1, 2, 0]
    x = np.arange(len(q) * 56, dtype="f").reshape(-1, 28, 2)
    s = Schedule(q, np.array([0, len(q)]), x)
    y = x.copy()
    y[1::2] += 1e6
    a, b = readings(s), readings(replace(s, values=y))
    assert len(STEPS) == 10
    for level in a:
        assert np.array_equal(a[level][0].logits, b[level][0].logits) == (level < 2)
        assert np.array_equal(a[level][0].axis, q[q[:, 6] <= level, 5])
    assert STEPS["thinraw"] == ("raw8", 1) and STEPS["pulse8"] == ("pulse8", 2)


def test_overlaps_are_billed_once_in_union_but_independently_addressable():
    cols = np.arange(16).reshape(2, 8)
    a, b, pos = indices((2, 32), {"a": cols, "b": cols + 3})
    assert len(a) == 22
    assert (pos[:, 20:] == -1).all()
    for seq in (cols, cols + 3):
        at = pos[np.arange(2)[:, None], seq]
        assert np.array_equal(b[at], seq)
        assert np.all(a[at] == np.arange(2)[:, None])
    with pytest.raises(ValueError):
        indices((2, 32), {"a": cols * 0})
