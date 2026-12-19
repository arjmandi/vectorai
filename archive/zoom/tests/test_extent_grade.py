from itertools import product

import numpy as np
import pytest

from src.breadth import METHODS as FIXED
from src.extent import BASE, METHODS
from src.extent_grade import Choices, comparisons, envelope, fixed_choices, grade, ideal, static


@pytest.mark.parametrize("seed", range(19))
def test_best_mixture(seed):
    a = np.random.default_rng(seed).random(13)
    v = envelope(a)
    for k in range(len(a)):
        best = max(
            [a[k]]
            + [
                (a[i] * (j - k) + a[j] * (k - i)) / (j - i)
                for i, j in product(range(k), range(k + 1, len(a)))
            ]
        )
        assert v[k] == pytest.approx(best)
    bad = a.copy()
    bad[3] = np.nan
    with pytest.raises(ValueError):
        envelope(bad)


def test_dual():
    fee = np.array([1.0, 4.0, 5.0, 1.0, 3.0, 5.0])
    response = np.array([[0, 0], [0.5, 0], [0, 0.5], [0, 0], [0, 0.5], [0.5, 0]])
    a = Choices("toy", np.repeat([0, 1], 3), fee, np.tile(response, (1, 2)))
    for target, needed in [([0.0, 0.0], 2), ([0.5, 0.5], 7), ([0.25, 0.25], 4.5), ([0.0, 1.0], 8)]:
        row, s = a.minimize(target * 2, 0.0)
        assert row["mean"] == pytest.approx(needed, abs=1e-8)
        assert row["lower"] <= needed
        assert np.min(s @ a.gain - target * 2) > -1e-7
        assert row["lower"] == row["integer"] / row["denominator"]
    with pytest.raises(ArithmeticError):
        a.minimize([1] * 4, 0)
    with pytest.raises(ValueError):
        a.minimize([0] * 3, 0)
    with pytest.raises(ValueError):
        a.minimize([0] * 4, -1)


def test_formula():
    book = np.repeat([24, 25, 37], 3)
    rank = np.array([[21, 0, 0, 0], [1, 22, 22, 23], [2, 3, 4, 5]] * 3)
    masks = dict(
        primary=book != 37,
        four=(book != 37) & (rank[:, -1] > 0),
        one=(book != 37) & (rank[:, -1] == 0),
    )
    a, c = grade(rank, np.arange(1, 513)[None, :], book, masks)
    assert c[7].tolist() == [2, 2, 0]
    assert c[21].tolist() == [4, 2, 2]
    assert np.allclose(
        a[0, 21], [2 / 3, 11 / 12, 0.5, 7 / 8, 1, 1, (2 / 3 + 11 / 24 + 0.5 + 7 / 16) / 2]
    )
    curves = {k: a for k in FIXED}
    u, v = static(curves)
    assert np.array_equal(u, v[0])
    x, y = fixed_choices(curves, book, masks)
    z = ideal(rank, book, masks)
    for system, cost in ((x, 23), (y, (23 * 2 + 8) / 3), (z, (21 + 23 + 8) * 2 / 9 + 8 / 3)):
        report, _ = system.minimize([1.0] * 4, 0.0)
        assert report["mean"] == pytest.approx(cost, abs=1e-8)
        assert cost - 0.001 < report["lower"] <= cost
    by_name = {k: a[:, BASE - 1 :] for k in (*FIXED, *METHODS, "by_book")}
    rows = comparisons(by_name, 200)
    assert all(r["radius"] < 1e-15 for r in rows)


def test_mixed_widths():
    n = 2
    fee = np.array([8.0, 16.0, 32.0])
    values = np.tile(np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]), (1, n))
    a = Choices("common", np.array([0, 0, 0]), fee, values)
    report, v = a.minimize([0.75, 0.5, 0.75, 0.5], 0)
    np.testing.assert_allclose(v, [0, 0.5, 0.5])
    assert report["mean"] == 24
    assert report["lower"] <= 24
    with pytest.raises(ValueError):
        Choices("bad", np.array([1, 1, 0]), fee, values).validate()
