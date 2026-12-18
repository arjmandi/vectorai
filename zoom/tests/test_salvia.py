import itertools
from collections import Counter

import numpy as np

from src.salvia import METRICS, changes, grade


def test_all_multiplicities_and_exact_addition():
    for a, b, c, s in itertools.product(range(6), repeat=4):
        t = grade("a" * a, "a" * b, "a" * c, Counter("a" * s))
        assert np.isclose(t[0], sum(t[1:4]))
        assert t[1] == (2 * min(a, b, c) / (b + c) if b + c else 0.0)
        extra = max(0, min(b, c) - a)
        assert t[2] == (2 * min(s, extra) / (b + c) if b + c else 0.0)
        assert t[5] == (t[0] if not a else 0.0)
        assert t[10] == int(b == c and c > a)


def test_same_new_words_different_order_is_no_exact_full_answer():
    z = grade("abb", "abdec", "abbcde", Counter("cde"))
    assert z[5] == z[6] == 1 and z[11] == 1 and z[12] == 0
    assert z[2] == 6 / 11 and z[3] == 0
    assert grade("", "", "", Counter())[4:13] == (0,) * 9


def test_change_paired_at_the_same_step():
    x = np.zeros((1, 3, len(METRICS)))
    x[0, :, 0] = [0.5, 0.4, 0.7]
    x[0, :, 5] = [0.7, 0.6, 0.2]
    x[0, :, 8] = [1, 0, 1]
    assert changes(x).tolist() == [[True, False, True, True, True, True]]
