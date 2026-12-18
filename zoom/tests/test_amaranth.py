from itertools import permutations, product
from types import SimpleNamespace

import numpy as np
import pytest

from src.amaranth import STRATEGIES, Dispatch, Reply, commit, upper
from src.guava import literal
from src.lychee import sequential
from src.overtake import Reader


def batched(bids, depth, budget, relax):
    n, k = bids.shape
    used = np.zeros(n, int)
    while budget:
        board = np.zeros_like(bids)
        for i in np.flatnonzero(depth > used):
            price = np.minimum.accumulate(bids[i, : depth[i]])[used[i] :]
            if relax:
                price[1:] = price[0]
            board[i, : len(price)] = price
        b = commit(board, budget)
        if not len(b):
            assert not np.any(board)
            break
        assert np.all(used[b] < depth[b]) and len(b) <= budget
        used[b] += 1
        budget -= len(b)
    return used


def test_all_two_question_streams_with_ties_stops_and_increases():
    for row in product([0.0, 1.0, 2.0], repeat=6):
        x = np.array(row).reshape(2, 3)
        d = np.cumprod(x > 0, axis=1).sum(1)
        for budget in range(7):
            calls = literal(x, d, np.ones(2, int), budget)
            expected = np.bincount([v[0] for v in calls], minlength=2)
            for relax in (True, False):
                assert np.array_equal(batched(x, d, budget, relax), expected)


def test_larger_heterogeneous_profiles():
    rng = np.random.default_rng(907)
    for _ in range(96):
        n = rng.integers(1, 36)
        x = rng.integers(1, 9, size=(n, 8)).astype(float)
        d = rng.integers(0, 9, n)
        budget = rng.integers(0, 8 * n + 1)
        calls = literal(x, d, np.ones(n, int), budget)
        expected = np.bincount([v[0] for v in calls], minlength=n)
        for relax in (True, False):
            assert np.array_equal(batched(x, d, budget, relax), expected)
    with pytest.raises(ValueError):
        commit(np.array([[1.0, 2.0]]), 1)
    with pytest.raises(ValueError):
        commit(np.array([[1.0, np.nan]]), 1)


def test_maximum_bottleneck_over_all_permutations():
    rng = np.random.default_rng(57853)
    for k in range(1, 9):
        for d in range(k):
            p = rng.random(k)
            p /= p.sum() + 0.1
            w = rng.choice([1.0, 3.0, 9.0, 11.0], size=k)
            missing = 1 - p.sum()
            a = rng.permutation(k)
            known = np.zeros(k)
            known[a[:d]] = rng.random(d)
            first = rng.random()
            all_bounds = [
                upper(p[None], w[None], [missing], known[None], [a[d]], [first], method)[0]
                for method in STRATEGIES
            ]
            best = np.zeros(k)
            for order in permutations(a[d + 1 :]):
                value = first
                best[0] = first
                for r, j in enumerate(order):
                    norm = missing + known.sum() + p[list(order[r:])].sum()
                    value = min(value, 0.25 ** (d + r) * p[j] * w[j] / norm)
                    best[r + 1] = max(best[r + 1], value)
            assert np.allclose(best, all_bounds[-1], rtol=2e-12, atol=0.0)
            assert np.all(np.diff(all_bounds, axis=0) <= 1.0e-12)
            assert np.all(np.array(all_bounds)[:, : k - d] >= best[: k - d] * (1.0 - 1.0e-14))
    with pytest.raises(ValueError):
        upper([[1]], [[1]], [0], [[1]], [0], [1.0], "count")


def test_exact_dispatch_with_masked_replies_and_sequential_posterior():
    rng = np.random.default_rng(147)
    n = 67
    obs = rng.random((n, 8, 7))
    obs[:, :, 6] = 170
    p = rng.random((n, 8))
    p /= p.sum(1, keepdims=True) + 0.4
    reader = Reader.__new__(Reader)
    reader.n = n
    reader.p, reader.missing = p, 1 - p.sum(1)
    reader.locator = np.argsort(rng.normal(size=(n, 8)), axis=1)
    reader.cost = obs[:, :, 6]
    reader.scores = tuple(np.sort(rng.normal(size=44)) for _ in range(2))
    reader.prior = rng.normal(size=(n, 8))
    reader.x = SimpleNamespace(after=lambda i, j, v: 0.01 + 0.93 * v[:, 5])
    first = rng.choice([1.0, 0.4, 0.3, 0.02], size=n)
    order, winner, base = sequential(reader, lambda i, j: obs[i, j], 2, 8, 4)
    bids = np.column_stack((first, base[:, 1:] * (0.25 ** np.arange(7))))
    alive = np.cumprod(bids > 0, axis=1).sum(1)
    for budget in [0, 1, 39, 67, 81, 135, 8 * n]:
        calls = literal(bids, alive, np.ones(n, int), budget)
        depth = np.bincount([v[0] for v in calls], minlength=n)
        for method in STRATEGIES:
            seen = np.zeros((n, 8), bool)

            def ask(i, j, seen=seen):
                assert len(np.unique(i)) == len(i) and not seen[i, j].any()
                seen[i, j] = True
                return Reply(obs[i, j], obs[i, j, 0], obs[i, j, 1] > 0.03)

            live = Dispatch(reader, first, method, True).run(ask, budget)
            assert np.array_equal(live.depth, depth)
            assert np.array_equal(seen, live.credit > 0)
            assert np.isnan(live.raw[~seen]).all()
            assert np.array_equal(live.order, np.where(np.arange(8) < depth[:, None], order, -1))
            i = np.flatnonzero(depth)
            assert np.array_equal(live.score[i].argmax(1), winner[i, depth[i] - 1])
            assert np.array_equal(live.price, np.where(np.arange(8) < depth[:, None], bids, 0))
            returned = live.deliver(np.full(n, 0.4), np.ones(n, bool))
            assert np.all((returned == 8) | seen[np.arange(n), np.minimum(7, returned)])
