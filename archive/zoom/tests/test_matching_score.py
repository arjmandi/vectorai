from fractions import Fraction

import numpy as np
import pytest

from src.matching_score import aggregate, champions, draws, effect, errors, lines


def test_parallel_tied_and_empty_lines():
    points = [(1, 9), (3, 4), (1, 9), (7, 7), (9, 2), (4, 5)]
    got = lines(points, "abcdef")
    assert got == [
        (Fraction(0), Fraction(2, 7), ("a", "c")),
        (Fraction(2, 7), Fraction(3, 4), ("b",)),
        (Fraction(3, 4), Fraction(1), ("e",)),
    ]
    with pytest.raises(ValueError):
        lines(points, "aaaade")


@pytest.mark.parametrize("seed", [17, 37, 77])
def test_envelope_exhaustive(seed):
    rng = np.random.default_rng(seed)
    x = rng.random((55, 2))
    names = np.arange(len(x))
    runs = lines(x, names)
    for t in np.linspace(0, 1, 1001):
        err = (1 - t) * x[:, 0] + t * x[:, 1]
        a = [names for lo, hi, names in runs if float(lo) <= t <= float(hi)]
        assert a and all(err[k] == pytest.approx(min(err)) for group in a for k in group)


def test_paired_works_on_whole_questions():
    owner = np.array([0, 0, 1, 2, 2, 2, 3])
    v = draws(owner, "books")
    np.testing.assert_array_equal(v[:, 0], v[:, 1])
    np.testing.assert_array_equal(v[:, 3], v[:, 5])
    assert (v[:, [0, 2, 3, 6]].sum(axis=1) == 4).all() and v.sum(axis=1).min() == 4
    q = draws(owner, "questions")
    assert (q[:, :2].sum(axis=1) == 2).all() and (q[:, 2] == 1).all()
    assert q.shape == (20000, 7)
    with pytest.raises(ValueError):
        draws(owner, "sample")


def test_pooled_gain_not_average_of_ratios():
    x = np.ones((2, 3, 5, 6))
    x[1, :, :, 0] = 4
    x[0, :, :, 1] = 0
    x[1, :, :, 1] = 4
    v = aggregate(np.array([[0, 1, 1, 1, 2], [5, 0, 0, 0, 0]]), x)[0]
    np.testing.assert_allclose(errors(v, 0.5), np.sqrt(0.8))
    np.testing.assert_allclose(errors(v, 0), 0)
    np.testing.assert_allclose(errors(v, 1), 1)
    x[1, 1, 0, 0] = 2
    with pytest.raises(ValueError):
        aggregate(np.ones((2, 5)), x)


def test_reselection_and_sign():
    x = np.tile([[0.1, 0.4, 0.15], [0.4, 0.15, 0.3]], (1100, 1))
    first = champions(x, np.array([0, 1]), ["a", "b", "c"])
    other = champions(x, np.array([2]), ["a", "b", "c"])
    r = effect(first, other)
    assert r["first"] == "a" and r["second"] == "c"
    assert r["gain_pp"] == pytest.approx(5.0)
    assert r["lo_pp"] == pytest.approx(5.0) and r["hi_pp"] == pytest.approx(15.0)
    assert r["positive"] == r["draws"] == 2199
