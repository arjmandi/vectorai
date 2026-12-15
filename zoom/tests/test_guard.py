from itertools import product

import numpy as np
import pytest

from src.duet import Rule, complete
from src.guard import protected
from src.inspection_pairs import Policy, full


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("order", ["current", "earlier"])
def test_correctness_and_reuse(seed, order):
    rng = np.random.default_rng(seed)
    n, k = 97, int(rng.integers(1, 8))

    def vector(*shape):
        return rng.integers(-5, 6, shape).astype(float)

    width = rng.integers(1, k + 1, n)
    prior = vector(n, k)
    x, y = vector(n, k), vector(n, k, 2)
    for a, b in product([1, 2], repeat=2):
        large = np.zeros_like(y, int)
        little = np.zeros_like(x, int)

        def read(i, j, d, large=large):
            assert (j < width[i]).all()
            np.add.at(large, (i, j, d), 1)
            return y[i, j, d]

        def tiny(i, j, little=little):
            assert (j < width[i]).all()
            np.add.at(little, (i, j), 1)
            return x[i, j]

        g = Policy(seed % 7, seed % 2 + 1, seed % 3 - 2, seed % 7 - 4, a)
        f = Rule(seed % 6, 1, 1, seed % 8, 1, 2, seed % 3 - 2, b)
        ans = protected(prior, width, tiny, read, g, f, order)
        r = full(prior, width, y, g)
        v = complete(prior, width, x, y, f)
        assert np.array_equal(ans.choice, np.where(r == k, k, v))
        assert np.array_equal(ans.big, large) and np.array_equal(ans.small, little)
        assert (ans.guard_samples <= large.sum((1, 2))).all()
        assert (ans.choice[r == k] == k).all()


def test_shortcuts():
    p = Policy(10, 1, 1, 1, 1)
    f = Rule(1, 1, 1, 1, 1, 1, 0, 1)
    for order in ["earlier", "current"]:
        r = protected([[11, 0], [-1, -1]], [2, 2], None, None, p, f, order)
        assert r.choice.tolist() == [0, 2]
        assert not r.big.any() and not r.small.any()
    with pytest.raises(ValueError):
        protected([[2]], [1], None, lambda *a: np.array([np.nan]), p, f, "earlier")
