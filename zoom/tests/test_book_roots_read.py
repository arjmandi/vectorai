"""Rank and word budget checks, independent of the original neural checkpoints."""

import numpy as np
import pytest

from src.book_roots_read import (
    MISS,
    Record,
    actual_limit,
    display,
    rank,
    verify_labels,
)


def test_ties_resolve_to_earlier_position_and_invalid_are_counted():
    x = np.array([[3.0, 3.0, 1.0, -2.0]])
    ids = np.array([[6, 0, 9, 7]])
    found = rank(ids, x, 11)
    assert np.array_equal(found[0, :4], [0, 6, 9, 7])
    assert np.all(found[0, 4:] == MISS)
    with pytest.raises(ValueError):
        rank(ids, x, 9)
    with pytest.raises(ValueError):
        rank(ids, np.full_like(x, np.inf), 10)


def test_places_only_nonoverlapping_anchors():
    verify_labels()
    price = np.full(134, 23, "i")
    cells = np.array([0, 5, 16, 19, 123, 128])
    r = Record(1, price, 2, ("cosine",))
    x = np.r_[np.arange(6)[None, :], np.arange(6)[None, ::-1]].astype(float)
    r.add("cosine", x, cells, 0)
    z = r.pack()
    d = display(z, "short")
    assert np.array_equal(d.costs[0, 0], [46, 92, 138])
    first, second = np.split(d.choices[0], 2)
    assert list(first >> 3) == list(cells)
    assert list((second >> 3) - len(price)) == list(cells)
    assert list(first & 7) == [3, 3, 2, 2, 1, 1]
    assert list(second & 7) == [1, 1, 2, 2, 3, 3]


def test_numerical_equilibrium_matches_brackets():
    from scipy.optimize import brentq

    a = np.random.default_rng(4114).uniform(-2.5, 2.5, (12, 4)).astype("f")
    weight = np.array([0.7, 0.1, 0.1, 0.1], "f")
    exact = actual_limit(a, weight)
    for values, result in zip(a, exact, strict=True):
        expected = brentq(lambda z, v=values: np.tanh(v.astype("d") + 0.45 * z) @ weight - z, -1, 1)
        assert abs(expected - result) < 1e-12
