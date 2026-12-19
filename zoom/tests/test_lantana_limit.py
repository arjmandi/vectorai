from itertools import product

import numpy as np
import pytest

from src.lantana_limit import classify, covers, integers, interval, narrow, solve, witness


def test_search_against_all_points():
    rng = np.random.default_rng(35846)
    for cap in (1, 3, 7):
        grid = [(u, v) for u, v in product(range(-cap, cap + 1), repeat=2) if abs(u - v) <= cap]
        for _ in range(120):
            o = rng.integers(-cap, cap + 1, size=(17, 6)).tolist()
            for e in o:
                for j in (0, 2, 4):
                    if rng.random() < 0.75:
                        e[j : j + 2] = sorted(e[j : j + 2])
            for box in o:
                t = narrow(box)
                assert [z for z in grid if covers(box, *z)] == [
                    z for z in grid if t and covers(t, *z)
                ]
            sol = solve(o, cap)
            expect = max(sum(covers(b, u, v) for b in o) for u, v in grid)
            assert sol.optimum == expect
            assert sol.base == sum(covers(b, 0, 0) for b in o)
            assert sol.local == sum(any(covers(b, *z) for z in grid) for b in o)


def test_ties_and_rationals():
    score = np.array([[0, 1, 1], [0.001, 0.001, 0.001], [1, 1, 0], [1, 1 + 2**-52, 0]])
    truth = np.array([1, 2, -1, 0])
    units, cap, scaled = integers(score)
    assert np.array_equal(classify(scaled, 0, 0), score.argmax(1))
    seq = [[0], [1], [2], [3], [0, 2], [0, 1, 3]]
    boxes = [interval(scaled, truth, q, cap) for q in seq]
    for u, v in product((-units, 0, 1, units), repeat=2):
        a = classify(scaled, u, v)
        raw = witness(score, truth, list(range(4)), units, u, v)
        assert np.array_equal(a, [z[2] for z in raw])
        for q, b in zip(seq, boxes, strict=True):
            assert covers(b, u, v) == np.all(a[q] == truth[q])
    assert solve([(1, 0) * 3], 1).optimum == 0
    with pytest.raises(ValueError):
        integers(np.array([[np.inf, 0, 1]]))


def test_direction_is_necessary_and_sufficient():
    rng = np.random.default_rng(384)
    for _ in range(360):
        score = rng.integers(-6, 7, (2, 3))
        a, b = rng.choice(3, size=2, replace=False)
        _, cap, scaled = integers(score)
        box = interval(scaled, [a, b], [0, 1], cap)
        assert (narrow(box) is not None) == (score[0, a] + score[1, b] > score[1, a] + score[0, b])
