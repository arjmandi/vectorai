from itertools import product

import numpy as np
import pytest

from src.edelweiss import integer, permutation_check, response, solve


def test_relations_match_all_reassignments_including_ties():
    rng = np.random.default_rng(128222)
    for n in range(1, 5):
        for _ in range(32):
            z, scale = integer(rng.integers(-2, 3, (n, 3)) * 0.03125)
            for y in product(range(3), repeat=n):
                c = solve(z, y)
                assert c.sign == permutation_check(z, y)
                if c.feasible():
                    for row, t in zip(z, y, strict=True):
                        assert all(
                            6 * row[t] + c.offset[t] > 6 * row[j] + c.offset[j]
                            for j in range(3)
                            if j != t
                        )
                if n == 2 and y[0] != y[1]:
                    assert c.sign == response(*z, *y)
            assert scale <= 32


def test_three_cycles_block_a_simultaneous_correction():
    z = [(0, 2, -3), (-3, 0, 2), (2, -3, 0)]
    y = (0, 1, 2)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert solve([z[i], z[j]], (y[i], y[j])).feasible()
    c = solve(z, y)
    assert c.cycle == 3 and c.sign < 0
    assert solve([(0, 2, 3)], [-1]).valid is False
    assert solve([(0, 0, 0)] * 2, [0, 1]).sign == 0
    assert solve([(0, 0, 0)] * 3, [2, 2, 2]).same


def test_simultaneous_widths_and_dyadic_precision():
    a = [(2, 0, 0), (1, 0, 0)]
    b = [(-1, 0, 0), (-2, 0, 0)]
    y = [0, 1]
    assert solve(a, y).feasible() and solve(b, y).feasible()
    assert not solve(a + b, y + y).feasible()
    z, _ = integer([[1.0, 0.0, 0.0], [1.0, 2.0**-80, 0.0]])
    assert solve(z, y).sign == 1
    with pytest.raises(ValueError):
        integer([[np.nan, 0, 1]])
