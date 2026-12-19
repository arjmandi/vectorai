import numpy as np

from src.lobelia import align, eligibility, marks, move


def test_reversal_and_match_count():
    rng = np.random.default_rng(16)
    for _ in range(90):
        a, b = [tuple(rng.integers(10, size=rng.integers(19))) for _ in range(2)]
        x, y = align(a, b)
        assert np.array_equal(np.array(a)[~x], np.array(b)[~y])
        back = align(b, a)
        assert np.array_equal(x, back[1]) and np.array_equal(y, back[0])
        if len(x):
            z = move(x)
            assert x.sum() == z.sum()
            assert (z & x).sum() == min((x & np.roll(x, k)).sum() for k in range(len(x)))


def test_one_sided_insert_and_same_visible_prefix():
    a = np.array(
        [
            [1, 7, 8, 2, 10, 2, 0],
            [1, 7, 8, 2, 10, 2, 0],
            [1, 7, 5, 8, 2, 10, 2],
            [1, 9, 8, 2, 10, 2, 0],
        ]
    )
    x, z = marks(a)
    for mask in x, z:
        assert not mask[:, :, :1].any() and not mask[:, :, 4:].any()
        assert not mask[0, 2].any() and mask[2, 0].sum() == 1
        assert np.array_equal(eligibility(np.array([0, 1, 1, -1]), mask).nonzero(), [[0], [0], [2]])
    assert x[2, 0, 2] and not z[2, 0, 2] and x[0, 3, 1] and x[3, 0, 1]
    assert not x[0, 1].any() and not x[1, 0].any()
