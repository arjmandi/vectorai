import numpy as np
import pytest

from src.holly import Sheet, mass, signature
from src.holly_upper import census, directed, sharp, upper_law


def test_ties_zero_and_infeasible_direction():
    x, y = np.array([2, 0, 4]), np.array([0, 1, 5])
    assert directed(x, y) == [(0, 1, 1), (2, 2, 4), (0, 2, 1)]
    assert directed(x * 0, y * 0) == []
    for inputs in ((y, x), (x, y + 1), (x.astype("f"), y), (x - 1, y - 1)):
        with pytest.raises(ValueError):
            directed(*inputs)


def test_overlong_conflict_requires_two_different_assignments():
    p, q = np.zeros((2, 4, 4), "i8")
    p[0, 2] = p[1, 1] = p[2, 3] = 1
    q[0, 1] = q[1, 3] = q[2, 2] = 1
    assert signature(p, 4) == signature(q, 4)
    h = Sheet.write(p, 4, 3)
    assert sharp(h, 3, 1, 2) == sharp(h, 3, 2, 3) == (0, 1)
    assert mass(p)[1, 2] == 1 and mass(q)[2, 3] == 1
    # Pairing both interior singletons would force (0,3), which is too long.
    with pytest.raises(ValueError):
        upper_law(p, 4, 3)
    assert census(4, 3, 3)[0]["conflicts"] > 0
    z = upper_law(p, 4, 4)
    assert z[1, 1] == z[2, 2] == z[0, 3] == 1


def test_diagonal_and_separated_cells_of_every_length():
    rng = np.random.default_rng(180377)
    for n in range(1, 25):
        a, b = np.indices((n, n))
        for w in set((1, n, max(1, n - 2), int(rng.integers(1, n + 1)))):
            p = rng.integers(0, 10**9, (n, n)) * ((a <= b) & (b - a < w))
            truth = mass(p)
            for step in set((1, 2, w, w + 2, n + 1, int(rng.integers(1, n + 1)))):
                h = Sheet.write(p, step, w)
                target = mass(upper_law(p, step, w)) if min(n, step) <= w else None
                for left in range(n):
                    for r in range(left + 1, n + 1):
                        lo, hi = sharp(h, w, left, r)
                        naive = h.bounds(left, r)
                        assert lo == naive[0] <= truth[left, r] <= hi <= naive[1]
                        if target is not None:
                            assert hi == target[left, r]


def test_empty_mass_and_separated_display():
    for m in (0, 1):
        p = np.diag([3, 0, 0, 0, 1]) * m
        for w in range(1, 6):
            h = Sheet.write(p, 8, w)
            assert sum(sharp(h, w, i, i + 1)[1] for i in (0, 2, 4)) == 4 * m
        assert np.array_equal(p, upper_law(p, 8, 5))
    assert census(3, 3, 0)[0]["queries"] == 8
