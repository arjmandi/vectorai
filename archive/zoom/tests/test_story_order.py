from itertools import product

import numpy as np
import pytest

from src.story_field import Path, compile_story
from src.story_order import chapter, schedule
from src.story_upper import Utility


@pytest.mark.parametrize("seed", range(47))
def test_all_restrictions_granularity(seed):
    rng = np.random.default_rng(seed + 96)
    n = rng.integers(2, 9)
    cost = rng.integers(1, 7, n)
    groups = np.r_[0, rng.integers(0, 2, n - 1).cumsum()]
    full = compile_story(cost, groups, rng.uniform(0, 1, n - 1), rng.integers(1, 6, n), size=9)
    at = Utility(full)
    for mask in product([0, 1], repeat=n):
        ix = np.flatnonzero(mask)
        assert np.isclose(at(ix), full.utility(ix))
    mk = np.round(full.rate)
    r = schedule(cost, mk, groups, book=(6, 15, 24), local=(4, 9, 16))
    levels = r.ranks()
    assert np.array_equal(np.sort(r.queue), np.arange(n))
    for j in np.unique(groups):
        k = np.flatnonzero(groups == j)
        a, b = k[0], k[-1] + 1
        g = r.restrict(a, b)
        branch = Path.from_rate(cost, -levels, a, b)
        assert np.array_equal(branch.order, g.queue)
        assert np.array_equal(np.concatenate(chapter(cost, mk, a, b, [4, 9, 16])), g.queue)
        first = 0
        for t in range(int(cost.sum()) + 1):
            selected = r.cut(t)
            assert cost[selected].sum() <= t
            local = selected[(selected >= a) & (selected < b)]
            assert set(g.queue[: len(local)]) == set(local)
            assert len(local) >= first
            first = len(local)
            assert set(g.cut(t)) == set(branch.cut(t)[1])
    revised = schedule(cost, full.rate, groups, book=(6, 15, 24), local=(4, 9, 16))
    for cap in range(int(cost.sum()) + 1):
        chosen = revised.cut(cap)
        assert at(chosen) <= full.path().bounds(cap)[1] + 1e-8


def test_order_exposure_and_blocked_queue():
    x = np.array([5, 2, 2, 4, 2])
    s = schedule(x, [5, 4, 3, 6, 6], [0, 0, 0, 1, 1], book=(5, 10), local=(4, 6))
    assert np.array_equal(s.cut(5), [1, 2])
    assert np.array_equal(s.cut(10), [1, 2, 3, 4])
    assert np.array_equal(s.cut(15), list(range(5)))
    with pytest.raises(ValueError):
        schedule(x, [3] * 5, [0] * 5, book=(3, 2))
