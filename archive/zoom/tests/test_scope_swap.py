import itertools

import numpy as np

from src.scope_swap import ALL, one, signed


def test_contrast_criteria_all_discrete_cases():
    for a, b, c, d in itertools.product(range(-3, 4), repeat=4):
        sign, fate, local, rest = signed((a, 0, b, 0, c, 0, d, 0))
        assert sign == (
            np.sign(a - b),
            np.sign(d - c),
            np.sign(a - c),
            np.sign(d - b),
            np.sign(a - c + d - b),
        )
        assert local + rest == a - b
        assert rest - local == c - d
        assert fate[0] == (a > b and c < d)
        assert fate[1] == (a < b and c > d)


def test_lattice_sum_preserves_low_order_signal():
    a = 1e16
    values = [a, a, 0, 1e-10, a, a, 1e-10, 0]
    s, f, local, rest = signed(values)
    assert s[0] == s[1] == 1 and f[0]
    assert local == 1e-10 and rest == 0


def test_unordered_assignment_is_distinct_from_free_decision():
    y = np.array([[0, 1], [0, 2], [0, -1], [0, 0], [1, 0]])
    g = np.array([0, 1, 2, 3, 0])
    x = np.zeros((4, len(y), 3))
    x[:, 0] = [[2, 1, 3], [1, 2, 3], [1, 2, 3], [2, 1, 3]]
    x[:, 1] = [[1, 0, 0], [0, 0, 1], [1, 0, 0], [0, 0, 1]]
    x[:, 4] = [[0, 1, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0]]
    alt = x.copy()
    alt[0, 4] = [0, 0, 1]
    result = one(x, alt, y, g, True)
    fields = dict(zip(ALL, result, strict=True))
    assert fields["supported"].tolist() == [1, 1, 0, 0, 1]
    assert fields["original"].tolist() == [1, 1, 0, 0, 1]
    assert fields["two_right"].tolist() == [1, 0, 0, 0, 1]
    assert fields["all_four"].tolist() == [0, 0, 0, 1, 1]
    assert fields["same_preference"].tolist() == [0, 1, 0, 0, 0]
    assert fields["moved_choices"].tolist() == [0, 0, 0, 0, 1]
    assert fields["moved_original"].sum() == 0
    assert fields["moved_a"].sum() == 0


def test_ties_do_not_count_as_strict_flips():
    y = np.array([[0, 1], [2, 1]])
    x = np.zeros((4, 2, 3))
    a = one(x, x, y, np.array([0, 1]), True)
    out = dict(zip(ALL, a.sum(1), strict=True))
    assert out["original"] == out["exchanged"] == out["two_right"] == 0
    assert out["tie_original"] == out["tie_exchanged"] == out["one_or_more_ties"] == 2
