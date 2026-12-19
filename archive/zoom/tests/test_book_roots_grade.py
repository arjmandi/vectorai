"""Exact source accounting when candidates or marked occurrences repeat."""

import numpy as np
import pytest

from src.book_roots_grade import CONTROLS, any_in, envelope, join, rank_one, ranks
from src.book_roots_read import MISS, PRIMARY
from src.novel_control_grade import Targets


def example():
    return Targets.load(
        24, {"target": [[0, 1], [2, 3], [4, 5]], "aligned": [[2, 3], [0], [1], [], [0], [0]]}, 6
    )


def pairs():
    p = np.full((3, 32), MISS, "H")
    p[:, :3] = [[2, 3, 4], [4, 3, 1], [0, 1, 2]]
    p[0, 3] = 0
    return p


def test_repeated_markers_and_missing_alignment():
    x = example()
    y, spent, amount = rank_one(x, pairs(), np.arange(6, dtype="i") + 1)
    assert np.array_equal(y, [[1, 1, 2, 2], [0, 1, 1, 1], [2, 2, 2, 2]])
    assert np.array_equal(x.eligible, [True, False, True])
    assert np.array_equal(amount[:, 2], [4, 3, 3])
    assert np.array_equal(spent[:, 1], [12, 11, 6])
    assert np.array_equal(
        y[:, 1] > 0,
        any_in(x, np.array([[0, 0, 1, 0, 0, 0], [0, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]])),
    )


def test_duplicate_read_and_gaps_rejected():
    x = example()
    price = np.arange(6, dtype="i") + 1
    for v in (2, MISS, 6):
        order = pairs()
        order[0, 1] = v
        with pytest.raises(ValueError):
            rank_one(x, order, price)


def test_questionwise_bounds_are_about_one_hit():
    t = example()
    price = np.ones(6, "i")
    keys = [*CONTROLS, PRIMARY, *[PRIMARY + f"_s{k}" for k in (4, 16, 64)]]
    z = dict(labels=np.asarray(keys), orders=np.repeat(pairs()[None, :, :], len(keys), axis=0))
    u = np.array([[0, 0, 9, 0, 7, 5], [0, 0, 0, 2, 2, 2], [0, 0, 2, 1, 1, 1]])
    v = u > 0
    v[1, 1] = v[2, 0] = True
    for k in ("ideal", "loose"):
        z[k + "_witness"] = u
        z[k + "_possible"] = v
    rr = ranks(t, z, price)
    w = envelope(t, z, rr)
    assert np.array_equal(w["ideal_first"], [9, 0, 0])
    assert np.array_equal(w["ideal_lower"], [True, False, False])
    assert w["ideal_upper"].all()
    with pytest.raises(ValueError):
        join(rr, rr)
