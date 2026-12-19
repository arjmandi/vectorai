from itertools import permutations

import numpy as np

from src.guava import Bursts, literal
from src.lychee import LIMITS, SIZE
from src.lychee_grade import all_bills, choose, constants
from src.lychee_stats import uniform_mean


def test_reassigned_expectation():
    rng = np.random.default_rng(10823)
    values = rng.normal(size=(2, 4, 3))
    rows = np.array([0, 1, 1, 0, 1])
    depths = np.array([1, 0, 3, 2, 2])
    freq = np.bincount(depths, minlength=4)[None, :]
    weights = np.bincount(rows)[None, :]
    total = uniform_mean(freq, values, weights, np.array([5]))
    expected = np.mean([values[rows, p].sum(0) for p in permutations(depths)], 0)
    np.testing.assert_allclose(total[0], expected)


def test_tuning_selects_correct_threshold_and_budget():
    x = np.zeros((SIZE, len(LIMITS), 11))
    x[3, :, :4] = 99.1
    x[17, :, :4] = 100
    x[17, :, 0] = 99.2
    x[18, :, :4] = 99.9
    x[18, :, 0] = 100.0
    x[19, :, :4] = 99.95
    x[19, :, 0] = 100.0
    x[20] = x[19]
    picked = choose(np.array([[100, 100, 100]]), x, np.ones(4))
    assert len(picked) == 53 and len(constants()) == 18
    assert picked["overall_48"] == (18, 48)
    assert picked["strict_48"] == (19, 48)


def test_fast_tuning_matches_literal_service():
    rng = np.random.default_rng(32748)
    n = 48
    pay = rng.normal(size=(n, 9, 11))
    pri = rng.integers(1, 10, (n, 8))
    amount = rng.integers(1, 9, n)
    k = n * np.array(LIMITS) // 64
    tab = Bursts.make(pri, amount)
    fast = all_bills(tab, pay, k)
    for b, y in zip(k, fast, strict=True):
        events = literal(pri, amount, np.ones(n, int), b)
        count = np.bincount([i for i, *_ in events], minlength=n)
        np.testing.assert_allclose(pay[np.arange(n), count].sum(0), y, atol=1e-10)
