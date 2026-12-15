from itertools import product

import numpy as np
import pytest

from src.accounts_kernel import kernel

pytest.importorskip("pybind11")


def score(x, cost, u, g, r):
    return (x @ u + (x[:, 1:] & x[:, :-1]) @ g) / (r + x @ cost)


def path_score(path, cost, u, g, r, cap):
    assert list(sorted(set(path))) == list(path)
    x = np.isin(np.arange(len(u)), path)
    assert cost[x].sum() <= cap
    return score(x[None], cost, u, g, r)[0]


@pytest.mark.parametrize("seed", range(121))
def test_best_known_gap(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 7
    a, b = sorted(rng.integers(1, 28, 2).tolist())
    r, s = rng.uniform(1, 20, 2)
    w = rng.uniform(0.25, 4)
    if seed % 3 == 0:
        u, v = rng.integers(-5, 12, (2, n))
        g, h = rng.integers(-1, 8, (2, n - 1))
    else:
        u, v = rng.uniform(-1, 10, (2, n))
        g, h = rng.uniform(-2, 6, (2, n - 1))
    c = rng.integers(1, 9, n)
    arms = np.array(list(product(range(3), repeat=n)))
    t = arms == 2
    d = arms > 0
    use = (t @ c <= a) & (d @ c <= b)
    f = score(t, c, u, g, r)
    q = score(d, c, v, h, s)
    best = (w * f + q)[use].max()
    single = f[t @ c <= a].max()
    free = q[d @ c <= b].max()
    first, x = kernel().one(c, u, g, a, r)
    assert abs(x - single) < 1.0e-10
    last, y = kernel().one(c, v, h, b, s, first)
    assert set(first) <= set(last)
    assert abs(y - q[(d @ c <= b) & d[:, first].all(1)].max()) < 1.0e-10
    assert abs(y - path_score(last, c, v, h, s, b)) < 1.0e-10
    for limit in [1, 2, 0]:
        p1, p2, obtained, bound, steps, joint, _ = kernel().joint(
            c, u, v, g, h, a, b, r, s, limit, 1.0e-11, w
        )
        assert set(p1) <= set(p2)
        assert abs(w * single + free - joint) < 1.0e-10
        assert (
            abs(obtained - w * path_score(p1, c, u, g, r, a) - path_score(p2, c, v, h, s, b))
            < 1.0e-10
        )
        assert obtained <= best + 1.0e-10
        assert bound >= best - 1.0e-10
        assert bound <= joint + 1.0e-10
        if limit:
            assert steps <= limit
        else:
            assert abs(obtained - best) < 1.0e-10 and bound - obtained <= 1.0e-10


def test_bad_calls():
    with pytest.raises(ValueError):
        kernel().one([0], [1], [], 10, 1)
    with pytest.raises(ValueError):
        kernel().one([1], [1], [], 1, 1, [1])
    with pytest.raises(ValueError):
        kernel().one([3], [1], [], 1, 1, [0])
    with pytest.raises(ValueError):
        kernel().joint([1], [1], [2], [], [], 3, 1, 1.0, 1.0)
