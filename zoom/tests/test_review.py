from functools import lru_cache
from itertools import product

import numpy as np
import pytest

from src.review import aggregate, cheap, chooser, hindsight, inspect, paired_rows


def cases(n, rng):
    m = np.zeros((2 * n, 8))
    m[1::2, 0] = 1
    m[:, 1] = 400
    m[:, 2] = rng.integers(0, 200, 2 * n)
    m[:, 3] = 144
    m[:, 4] = np.repeat(rng.integers(1, 85, n), 2)
    m[:, 5:7] = rng.normal(size=(2 * n, 2))
    m[:, 7] = 1
    return m, rng.normal(size=(2 * n, 3))


def test_invariants():
    rng = np.random.default_rng(42)
    a = aggregate(*cases(1, rng))
    m, s = cases(13, rng)
    b = aggregate(m, s)
    c = aggregate(m, s + 3)
    assert all(a[k].shape == b[k].shape for k in a)
    assert all(np.isfinite(a[k]).all() for k in a)
    np.testing.assert_allclose(b["raw"], c["raw"], atol=1.0e-12)
    z = cheap(m)
    assert z.shape[0] == 13
    with pytest.raises(ValueError):
        paired_rows(m[1:], s[1:])
    with pytest.raises(ValueError):
        paired_rows(m[::-1], s[::-1])


@pytest.mark.parametrize("seed", range(36))
def test_certificates(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 5
    k = rng.integers(1, n + 1)
    votes = rng.random((n, 2)) < rng.random()
    length = rng.integers(1, 6, (n, 2))
    floor = hindsight(votes, length, k)
    label = (~votes.any(1)).sum() >= k
    cost = int(length.sum())
    for test in product((False, True), repeat=2 * n):
        mask = np.array(test).reshape(n, 2)
        forced_yes = ((~votes & mask).all(1)).sum() >= k
        forced_no = ((votes & mask).any(1)).sum() > n - k
        if forced_yes or forced_no:
            assert forced_yes == label
            cost = min(cost, int(length[mask].sum()))
    assert cost == floor
    for mode in ("original", "risk", "pass", "adaptive", "overlap"):
        seen = set()

        def probe(i, j, seen=seen):
            assert (i, j) not in seen
            seen.add((i, j))
            return votes[i, j]

        r = inspect(probe, rng.random(n), rng.random((n, 2)), length, k, mode)
        assert r.flag == label
        assert r.tokens >= floor
        assert set(r.read) == seen
        assert len(r.read) == len(seen)
        assert r.tokens == sum(length[ij] for ij in seen)


@pytest.mark.parametrize("seed", range(65))
def test_two_direction_matches_best_tree(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 7
    p = rng.random(n)
    if seed % 3 == 0:
        p = rng.integers(0, 5, n) * 0.25
    # Cost within one test may depend on the result.
    cplus, cminus = rng.random((2, n)) + 0.2
    cost = p * cplus + (1.0 - p) * cminus

    @lru_cache(None)
    def value(remaining, k):
        if k == 0 or len(remaining) < k:
            return 0.0
        cols = np.asarray(remaining)
        c = chooser(p[cols], k, cost[cols])
        q = []
        for i in remaining:
            rest = tuple(j for j in remaining if j != i)
            q.append(
                p[i] * (cplus[i] + value(rest, k - 1)) + (1.0 - p[i]) * (cminus[i] + value(rest, k))
            )
        assert q[c] == pytest.approx(min(q))
        return min(q)

    for k in range(1, n + 1):
        value(tuple(range(n)), k)


@pytest.mark.parametrize(
    "p,k,c", [([], 1, []), ([-0.1], 1, [1]), ([2], 1, [2]), ([0.1], 0, [1]), ([0.1], 1, [0])]
)
def test_bad(p, k, c):
    with pytest.raises(ValueError):
        chooser(p, k, c)
