import numpy as np
import pytest

from experiments.carry_plan import choose
from src.carry import METHODS, build, verify
from src.carry_grade import charges, comparison, costs, quality


def test_machine_threshold():
    grid, pick = choose(
        np.array([[-0.1, 1.29, 1.32], [2.0, -3.0, 1.4]]), np.array([[0, 0, 1], [1, 0, 1]], bool)
    )
    assert len(grid) == 161
    assert pick["threshold"] == 1.3
    assert pick["correct"] == 6


def test_observed_route_charge_and_costs():
    n = 8
    orders = np.tile(np.arange(32, dtype="i"), (n, 8, 1))
    for m in range(8):
        orders[:, m, 7] = 40 + (m & 1)
        orders[:, m, 15] = 42 + ((m >> 1) & 1)
    args = orders, np.full((n, 8), 0.125), np.tile(np.array([[2, 12, 100]]), (n, 1)), (1, 1, 1)
    out = verify(*args, *build(*args))
    s = costs(out, np.arange(n), args[2])
    np.testing.assert_array_equal(s["bill"][:, 2], 2.0)
    np.testing.assert_array_equal(s["bill"][:, 4], 6.0)
    data = {("machine", "main"): s}
    labels = np.array([24, 24, 24, 25, 25, 25, 35, 37])
    bills, works = charges(data, labels)
    assert bills[2]["cost"] == 2
    assert bills[2]["pooled"] == 16
    assert bills[2]["all_pooled"] == 912
    assert len(works) == 3 * len(METHODS)
    rows = comparison(data, labels)
    assert sum(v["primary"] for v in rows) == 2
    compare = next(v for v in rows if v["left"] == "reduction")
    assert compare["adjusted_low"] == pytest.approx(4.0)
    assert compare["wins"] == 8


def test_work_averages_and_lost_source_guard():
    a = np.ones((4, 3, 5))
    a[0, :, 2] = 0
    values = {("ideal", "main", "teacher"): a, ("ideal", "main", "adaptive"): np.ones_like(a)}
    result = quality(values, np.array([35, 37, 39, 39]), np.array([4, 3, 2, 1]))
    assert len(result) == 12
    assert result[0]["complete"] == pytest.approx(0.75)
    assert result[-1]["gain"] == 1
    values["ideal", "main", "adaptive"][1, 1, 2] = 0
    with pytest.raises(ArithmeticError):
        quality(values, np.array([35, 37, 39, 39]), np.array([4, 3, 2, 1]))
