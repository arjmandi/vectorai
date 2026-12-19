from itertools import permutations

import numpy as np
import pytest

from src.pair_release import check_pair, equality, key, labels, lookup, order, rounded, scores


def test_bad_files_dont_join():
    assert lookup(b'{"x":[1,2],"y":[4,3]}') == {"x": [1, 2], "y": [4, 3]}
    for x in (b'{"x":[1,2],"x":[2,1]}', b'{"x":[1,1]}', b'{"x":[false,2]}'):
        with pytest.raises(ValueError):
            lookup(x)


def test_sorting_is_bijection():
    items = ["w", "c", "h", "a"]
    g, p, h = order(items, [0, 3], [2, 3], key)
    for x in permutations(items):
        a, b, count = order(x, [x.index("w"), x.index("a")], [x.index("h"), x.index("a")], key)
        assert np.array_equal(a, g) and np.array_equal(b, p) and count == h == 1
    with pytest.raises(ValueError):
        order(items, [1, 3], [4, 2], key)


def test_unordered_pair_sets():
    x = np.array([[[0, 3], [1, 2]], [[3, 0], [1, 3]], [[1, 2], [4, 3]]])
    y = np.array([[3, 0], [2, 1]])
    assert np.array_equal(scores(x, y, np.array([4, 5])), [[2, 2], [2, 1], [0, 0]])
    assert np.array_equal(equality(x), [[0, 0], [0, 1], [1, 2]])
    assert np.array_equal(labels(["Q1", " Q1 ", "q2", "q2 "]), [0, 0, 1, 1])
    with pytest.raises(ValueError):
        scores(x, y, np.array([4, 4]))


def test_two_support_rounding():
    assert rounded(7405, 9752) == [7221]
    assert rounded(7405, 9802) == []
    assert rounded(2 * 7405, 9868) == [14614, 14615]
    assert check_pair(7405, 9752, 9868)["fixed_possible"] == 2
    assert check_pair(1000, 9500, 9750)["fixed_possible"] == 1
    assert check_pair(1000, 9500, 9760)["fixed_possible"] == 0
    assert check_pair(1000, 9500, 9400)["fixed_possible"] == 0
