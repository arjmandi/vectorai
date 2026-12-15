from itertools import product

import numpy as np
import pytest
from rapidfuzz.distance import LCSseq

from src.window_chain import direct, rewards, solve


@pytest.mark.parametrize("seed", range(56))
def test_grid_exhaustive(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 5
    k = 1 + seed % 4
    tables = []
    for j in range(k):
        vals = rng.integers(-5, 7, (1 + min(j + 1, n), n + 1)).astype(float)
        vals[0] = 0
        tables.append(vals)
    poss = [
        [(0, 0)] + [(s, s + w) for w in range(1, len(a)) for s in range(n + 1 - w)] for a in tables
    ]
    want = -np.inf
    for intervals in product(*poss):
        if all(
            a == b or (c <= a and b <= d)
            for (a, b), (c, d) in zip(intervals, intervals[1:], strict=False)
        ):
            want = max(want, sum(t[b - a, a] for t, (a, b) in zip(tables, intervals, strict=True)))
    got = solve(tables)
    assert got.nested() and sum(got.values) == want
    assert sum(direct(tables, "independent").values) >= want
    for order in ["forward", "backward"]:
        plan = direct(tables, order)
        assert plan.nested() and sum(plan.values) <= want


@pytest.mark.parametrize("n", [0, 1, 2, 63, 64, 65, 127, 128, 129, 130, 256, 394, 997])
@pytest.mark.parametrize("alpha", [1, 2, 4, 50, 1000])
def test_substrings(n, alpha):
    rng = np.random.default_rng(n + alpha)
    s = [rng.integers(alpha, size=rng.integers(10)).tolist() for i in range(42)]
    t = rng.integers(alpha, size=n).tolist()
    b = {0, 7, 9, 13, 39, 42}
    raw = rewards(s, t, 40)
    complete = rewards(s, t, 40, b)
    for k, i in np.ndindex(raw.shape):
        if i + k > len(s):
            assert not np.isfinite(raw[k, i])
            continue
        seq = sum(s[i : i + k], [])
        want = 2 * LCSseq.similarity(seq, t) / max(len(seq) + len(t), 1)
        assert raw[k, i] == want
        if k == 0 or (i in b and i + k in b):
            assert complete[k, i] == want
        else:
            assert complete[k, i] == -np.inf


def test_invalid():
    with pytest.raises(ValueError):
        solve([])
    with pytest.raises(ValueError):
        solve([np.ones((2, 2))])
    with pytest.raises(ValueError):
        direct([np.zeros((2, 2))], "bad")
    with pytest.raises(ValueError):
        rewards([[1]], [], 1, [2])
    with pytest.raises(ValueError):
        rewards([], [], -1)
    with pytest.raises(ValueError):
        direct([np.array([[0, 0], [1, 1]]), np.zeros((1, 2))], "forward")
    assert solve([np.array([[0, 0], [1, 1]]), np.zeros((1, 2))]).mean() == 0


def test_many_levels():
    rng = np.random.default_rng(42)
    tables = [rng.random((j + 2, 150)) for j in range(90)]
    for t in tables:
        t[0] = 0
    solved = solve(tables)
    assert solved.nested()
    assert solved.mean() >= max(direct(tables, k).mean() for k in ["forward", "backward"])
