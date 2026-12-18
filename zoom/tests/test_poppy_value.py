import numpy as np

from src.poppy_features import BLOCKS
from src.poppy_value import ORDER, Book, alter, center, folds, layout, training, transform


def test_singleton_levels_and_books_have_the_same_voice():
    sizes = np.array([[1, 4, 2], [9, 1, 1]])
    x = np.arange(sizes.sum() * 3).reshape(-1, 3)
    y = np.column_stack([np.linspace(0, 1, len(x)), np.arange(len(x)) % 2])
    b = Book("1", x, ("a", "b", "c"), sizes, y).audit()
    result, w = training([b])
    assert np.array_equal(result[:, :2], y)
    assert np.allclose(result[:, 2:], center(y, sizes))
    cuts = np.cumsum(sizes.ravel())[:-1]
    groups = np.split(result, cuts)
    assert all(np.allclose(g[:, 2:].mean(0), 0) for g in groups)
    assert all(np.isclose(v.sum(), len(y) / 6) for v in np.split(w, cuts))
    assert np.allclose(w.mean(), 1)


def test_all_negative_controls_share_a_legal_permutation():
    fields = tuple(k + "__col" for k in BLOCKS)
    n = len(BLOCKS)
    sizes = np.array([[8, 6, 9], [7, 10, 1]])
    x = np.arange(n * sizes.sum()).reshape(-1, n)
    alt = alter(x, fields, sizes)
    indices = layout(fields)
    assert tuple(indices) == ORDER
    assert np.array_equal(transform(x, fields, sizes, "shuffle", indices), alt)
    assert np.array_equal(transform(x, fields, sizes, "combined", indices), x)
    parts = np.cumsum(sizes.ravel())[:-1]
    did_move = False
    for p, q in zip(np.split(x, parts), np.split(alt, parts), strict=True):
        assert np.array_equal(p[:, indices["step"]], q[:, indices["step"]])
        shifted = [BLOCKS.index(k) for k in ("slope", "tilt", "walk")]
        assert sorted(map(tuple, p[:, shifted])) == sorted(map(tuple, q[:, shifted]))
        did_move = did_move or not np.array_equal(p, q)
    assert did_move
    unseen = []
    for j in range(4):
        train, test = folds(16, j)
        assert not set(train).intersection(test) and len(train) == 12 and len(test) == 4
        unseen.extend(test)
    assert sorted(unseen) == list(range(16))
