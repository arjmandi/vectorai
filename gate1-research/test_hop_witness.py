"""One broken and one exact occurrence, paragraph edges and missing pre-projection."""

import numpy as np
import pytest

pytest.importorskip("mlx.core")
from hop_witness import event, inspect


def test_edges():
    r = np.arange(60)
    x = r.copy()
    x[[0, 1, 18, 42, 51]] = 99
    y = r.copy()
    y[[10, 18, 51]] = 99
    a = dict(lo=1, hi=51, exact=[(1, 2), (42, 43)])
    got = inspect(r, x, y, a)
    assert got == [
        dict(answer=[1, 2], bounds=[1, 10], initial=[1], final=[]),
        dict(answer=[42, 43], bounds=[34, 51], initial=[42], final=[]),
    ]
    y[9] = 101
    z = inspect(r, None, y, a)
    assert z[0]["initial"] is None and z[0]["final"] == [9] and not z[1]["final"]


def test_invalid():
    r = np.arange(8)
    for a in (dict(lo=1, hi=5, exact=[(0, 1)]), dict(lo=0, hi=5, exact=[(1, 6)])):
        with pytest.raises(ValueError):
            inspect(r, r, r, a)
    with pytest.raises(ValueError):
        inspect(r, r[:-1], r, {})


class Toy:
    @staticmethod
    def decode(seq, **kwargs):
        return str(seq[0])


def test_unique():
    entry = event(
        Toy(),
        np.array([3]),
        np.array([4]),
        np.array([3]),
        0,
        np.array([[3, 4, 0]]),
        np.array([[True, False, False]]),
        np.array([[1, -1, 0]]),
    )
    assert entry["signs"] == 2 and entry["initial_error"] == 1 and entry["final_error"] == 0
    assert entry["alternatives"] == 1 and entry["compatible"] == 1 and entry["initial_allowed"] == 0
