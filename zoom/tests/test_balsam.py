from itertools import product

import numpy as np

from src.balsam import alternate, count_views, families


def test_repeated_and_absent_observations():
    w = np.cumsum([[0, *v] for v in product([0, 2], repeat=3)], 1)
    rng = np.random.default_rng(42)
    z = rng.normal(size=(8, 7, 2, 3))
    a = z[np.arange(8)[:, None], w]
    x = alternate(a, w, False)
    y = alternate(a, w, True)
    check = count_views(w)
    assert [r["earlier"] for r in check] == [0, 2, 4]
    assert check[-1]["two_earlier"] == 1
    assert np.array_equal(x[:, :2], y[:, :2])
    assert np.array_equal(x[:, 3][w[:, 3] == w[:, 2]], x[:, 2][w[:, 3] == w[:, 2]])
    assert not np.array_equal(x[:, -1], y[:, -1])
    assert [len(v) for v in families()] == [87, 87, 36]
