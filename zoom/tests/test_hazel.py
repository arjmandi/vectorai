import numpy as np

from src.hazel import END, Tree, merge, parts, prefix


def test_touching_does_not_cross_passage():
    intervals = [(4, 8, 11, 0), (2, 0, 3, 1), (4, 7, 9, 2), (4, 5, 7, 3), (3, 3, 5, 4)]
    assert merge(intervals) == [(4, 5, 11, 0), (2, 0, 3, 1), (3, 3, 5, 4)]
    pieces = [(2, 7, 10, 1, "Æ   word\none."), (2, 11, 12, 2, "him")]
    assert list(parts(pieces)) == [
        (0, 7, 0, 2, 1),
        (0, 8, 4, 2, 1),
        (0, 9, 9, 2, 1),
        (1, 11, 0, 2, 2),
    ]


def test_ambiguous_starts_and_terminal_tokens():
    x = np.array([prefix(z) for z in [[8], [8], [8, 7], [8, 3, 4], [8, 3, 4, 9], [7]]])
    tree = Tree.make(x)
    s = tree.resolution()
    assert tree.tokens[tree.reached[0, -1]] == (8, END)
    np.testing.assert_array_equal(s[0], [6, 5, 2, 2, 2, 2, 2])
    np.testing.assert_array_equal(s[3], [6, 5, 2, 2, 1, 1, 1])
    np.testing.assert_array_equal(s[-1], [6, 1, 1, 1, 1, 1, 1])
    assert len(tree.parents()) == 4


def test_exact_resolution_all_prefixes():
    rng = np.random.default_rng(5392)
    a = rng.integers(0, 6, (313, 6))
    for k in range(1, 7):
        x = Tree.make(a, k)
        s = x.resolution()
        for u in range(1, k + 1):
            _, rev, freq = np.unique(a[:, :u], axis=0, return_inverse=True, return_counts=True)
            np.testing.assert_array_equal(s[:, u], freq[rev])
