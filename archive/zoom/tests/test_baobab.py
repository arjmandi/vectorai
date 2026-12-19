from itertools import product

import numpy as np
import pytest

from src.baobab import (
    BILLS,
    FLAGS,
    TOL,
    Chain,
    examine,
    frontier,
    intervals,
    ordinary,
    realize,
    replay,
    sweep,
)
from src.guava import Bursts, literal
from src.mango_stats import envelope


def small(seed=273):
    r = np.random.default_rng(seed)
    n = 11
    # Deliberately create unavailable tails, short bursts and ties in effective priorities.
    bids = r.integers(1, 6, (n, 8)).astype("d")
    depth = r.integers(0, 9, n)
    clusters = r.integers(0, 4, n)
    points = r.random((n, 9, 4))
    return bids, depth, points, clusters


def test_repetition_preserves_each_copy_successors():
    for seed in range(10):
        bids, h, v, g = small(seed)
        chain = Chain.make(bids, h, v, g, 4)
        w = np.array([2, 0, 1, 3])
        actual = chain.totals(w)
        copies = w[g]
        total = v[:, 0].T @ copies
        assert np.allclose(total, actual[0])
        events = literal(bids, h, copies, len(actual) + 2)
        assert len(actual) == 1 + len(events)
        for z, (i, _c, k) in enumerate(events, 1):
            total += v[i, k + 1] - v[i, k]
            assert np.allclose(total, actual[z])
        # Existing multi-draw allocator is an independent summation path.
        a = Bursts.make(bids, h)
        limits = np.arange(len(actual))
        b, used = a.apply(g, np.tile(w, (len(limits), 1)), limits, v)
        assert np.array_equal(used, limits) and np.allclose(actual, b)


def test_cutoffs_at_unreachable_steps_short_terminal_and_zero():
    for unit in (1, 3, 11):
        for n in range(1, 13):
            for m in {0, 1, n // 2, n, 2 * n, 8 * n}:
                a = realize(n, m, unit)
                assert a[-1] == m and a[0] == 0
                masks = [np.arange(m + 1) % 3 == 0, np.arange(m + 1) == m, np.ones(m + 1, bool)]
                for mask in masks:
                    present = np.zeros(8 * unit + 1, bool)
                    for left, right in ordinary(intervals(mask), n, m, unit):
                        present[left:right] = True
                    assert np.array_equal(present, mask[a])


def test_hull_matches_all_pairwise_mixtures_with_unused_work():
    r = np.random.default_rng(515)
    for n in (1, 4, 91):
        for panel in [
            r.random(9),
            np.arange(9),
            np.arange(9)[::-1],
            r.integers(0, 3, size=9),
            *r.random((8, 9)),
        ]:
            x = np.arange(8 * n + 1) / n
            truth = envelope(np.tile(panel, (len(x), 1)), x)[2]
            assert np.allclose(frontier(panel, n, 8 * n), truth, atol=1e-14)


def test_zero_missing_and_nonmonotone_quality():
    v = np.repeat(np.array([1.0, 0.4, 1.0, 0.5, 0.9])[:, None], 4, axis=1)
    args = (np.ones(4), np.full(4, 0.9), np.array([6.0, 5.0]), np.full(9, 0.3))
    _, _, t = examine(v, *args)
    assert np.array_equal(t[0][0][FLAGS.index("joint")], [True, False, True, False, False])
    assert np.array_equal(t[0][0][FLAGS.index("skip_price")], [True, False, True, False, True])
    assert examine(v, np.array([1, 1, 0, 0]), *args[1:]) is None


def test_sweep_against_every_earlier_sample_from_literal_or_mixture():
    bids, h, v, g = small(90)
    w = np.array([[1, 1, 1, 1], [0, 2, 1, 1], [3, 1, 0, 0], [1, 1, 2, 0]], int)
    c = w @ np.bincount(g, minlength=4)
    count = np.tile(c[:, None], (1, 4))
    ref = np.full((4, 4), 0.25)
    p = np.array([[0.4, 0.4], [4.0, 2.0], [5.0, 2.0], [5.0, 3.0]])
    z = np.random.default_rng(3).uniform(0.05, 0.4, (4, 9))
    chain = Chain.make(bids, h, v, g, 4)
    record = sweep(chain, w, count, ref, p, z)
    assert replay(record)
    for j in range(len(w)):
        top = chain.totals(w[j])
        for k, r in enumerate(BILLS):
            n = int(c[j])
            a = min(len(top) - 1, n * r // 2048)
            b = envelope(z[j : j + 1], np.array([a / n]))[2][0]
            assert np.allclose(record["samples"][j, k], np.r_[a, top[a] / n, b])
    for t, b in product(range(len(TOL)), (0, 2, 400, 1535, 3000, 8900, 16384)):
        count_j = 0
        for j in range(1, len(w)):
            n = int(c[j])
            answers = chain.totals(w[j])
            k = min(n * b // 2048, len(answers) - 1)
            m = envelope(z[j : j + 1], np.array([k / n]))[2][0]
            count_j += int(
                np.min(answers[k] / n) >= 0.25 - TOL[t]
                and answers[k, 0] / n > m
                and 2 * k / n <= p[j, t]
            )
        assert count_j == record["aggregate"][t, FLAGS.index("joint"), b]
    record["aggregate"][0, FLAGS.index("joint"), 1535] += 1
    with pytest.raises(ValueError):
        replay(record)
