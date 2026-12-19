from fractions import Fraction

import numpy as np

from src.marigold import (
    ANCHORS,
    carry,
    clamp,
    coefficients,
    direct,
    exact,
    response,
    smooth,
    training_counts,
    validate,
)


def test_seven_moment_identity_and_exact_bound():
    a = validate(64)
    assert a["peak"] == 49 and abs(exact(49)) == Fraction(169576, 22189245)
    assert a["relative"] < 0.000059
    assert validate(512)["relative"] < 1
    n = np.array([1.0, 2.0, 3.0, 100.0, 1e4])
    assert np.allclose(coefficients(n) @ response(ANCHORS).T, 1 / (n[:, None] + ANCHORS))
    assert np.array_equal(coefficients(ANCHORS), np.eye(7))


def test_exponential_average_and_local_sums_stop_at_piece_boundary():
    rng = np.random.default_rng(42)
    g = np.repeat(np.arange(5), [2, 1, 7, 3, 111])
    x = rng.normal(size=(len(g), 3))
    for scale in (3, 12):
        a, b = carry(x, g, scale)
        y, z = direct(x, g, scale)
        assert np.allclose(a, y) and np.allclose(b, z)
        out = smooth(x, g, scale)
        for i, k in enumerate(g):
            expected = x[(np.abs(i - np.arange(len(g))) <= scale) & (g == k)].mean(0)
            np.testing.assert_allclose(out[i], expected, atol=1e-12)
        x[0] *= 100.0


def test_repeatable_copies_without_double_credit():
    terms = ["x", "x", "x", "b", "b", "y"]
    rank = np.array([1, 2, 3, 1, 2, 1])
    y, lens = training_counts(terms, rank, {"x"}, "xabx")
    assert y.tolist() == [1, 1, 0, 1, 0, 0] and lens.tolist() == [4, 2]
    p = clamp([0.4, 0.8, 0.6, 0.7, 0.1, 0.8], rank)
    np.testing.assert_array_equal(p, [0.4, 0.4, 0.4, 0.7, 0.1, 0.8])
