import numpy as np
import pytest

from src.holly import Sheet, couple, exhaustive, extreme, mass, menu


def test_all_pairings_use_same_minimizer_and_upper_can_be_loose():
    p = np.zeros((4, 4), "i8")
    p[0, 3] = p[1, 2] = 1
    s = Sheet.write(p, 4, 4)
    q = extreme(p, 4, 4)
    assert q[0, 2] == q[1, 3] == 1
    assert s.bounds(1, 3) == (0, 1)
    assert mass(p)[1, 3] == 1 and mass(q)[1, 3] == 0
    z = np.diag([1, 0, 1])
    s = Sheet.write(z, 5, 3)
    assert s.bounds(1, 2) == (0, 1) and np.array_equal(extreme(z, 5, 3), z)
    assert (1, 2) not in s.edges
    with pytest.raises(ValueError):
        s.edge(1, 2)
    a = exhaustive(4, 4, 2)
    assert a[0]["multiple"] and a[0]["ambiguous"] and a[0]["loose"]
    assert a[-1]["multiple"] == a[-1]["loose"] == 0


def test_empty_null_and_incomplete_cells():
    runs, on = menu(5)
    assert on.shape == (32, 15) and on[0].sum() == 0
    assert [a for k, a in enumerate(runs) if on[21, k]] == [(0, 1), (2, 3), (4, 5)]
    for p in (np.zeros((5, 5), "i8"), np.diag([1, 2, 4, 8, 16])):
        for step in (8, 4, 3, 2, 1):
            h = Sheet.write(p, step, 1)
            for i, j in runs:
                left, u = h.bounds(i, j)
                assert left == p[i:j].sum() <= u
    with pytest.raises(ValueError):
        Sheet.write(np.ones((4, 4), "i8"), 3, 4)
    with pytest.raises(ValueError):
        Sheet.write(np.array([[0, 1], [0, 0]]), 2, 1)
    with pytest.raises(ValueError):
        Sheet.write(np.diag([0, -1]), 2, 1)


def test_illegal_quantile_pairs_and_integer_conservation():
    x = np.array([1, 2, 0])
    y = np.array([0, 2, 1])
    assert couple(x, y, 2) == [(0, 1, 1), (1, 1, 1), (1, 2, 1)]
    with pytest.raises(ValueError):
        couple(y, x, 3)
    with pytest.raises(ValueError):
        couple(x, y, 1)
    with pytest.raises(ValueError):
        couple(x, y + 1, 3)


def test_field_equals_integer_difference_and_encloses_disjoint_runs():
    rng = np.random.default_rng(413)
    for n in range(1, 11):
        for w in set((1, n, max(1, n - 2))):
            a, b = np.indices((n, n))
            p = rng.integers(0, 500, (n, n)) * ((a <= b) & (b - a < w))
            truth = mass(p)
            assert np.array_equal(p, -np.diff(np.diff(truth, axis=0), axis=1))
            for step in (1, 2, 3, 4, n + 2):
                h = Sheet.write(p, step, w)
                joint = mass(extreme(p, step, w))
                for i in range(n):
                    for j in range(i + 1, n + 1):
                        left, u = h.bounds(i, j)
                        assert left == joint[i, j] <= truth[i, j] <= u
                        assert u - left <= p.sum() / 2
                        if i % step == 0 or j % step == 0 or j == n:
                            assert u == left


def test_separated_runs_cannot_use_more_than_the_total_mass():
    p = np.diag([3, 0, 0, 0, 1])
    s = Sheet.write(p, 8, 1)
    runs = ((0, 1), (2, 3), (4, 5))
    a, b = np.array([s.bounds(i, j) for i, j in runs]).sum(0)
    assert a == 4 and b == 5 and p.sum() == 4
    z = exhaustive(5, 1, 4)
    assert z[0]["capped"] > 0 and z[-1]["capped"] == 0
