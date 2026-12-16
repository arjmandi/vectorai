from itertools import combinations, permutations

import numpy as np
import pytest

from src.referral_bound import cumulative, envelope, schedule, verify_curve


def brute(x, y):
    n = len(x)
    choices = []
    best = []
    for k in range(n + 1):
        valid = []
        h, d = 0, 1
        for js in combinations(range(2 * n), k):
            idx = [j for j in js if j < n]
            s = x.copy()
            s[idx] = y[idx]
            a, b = s[:, 0].sum(), s[:, 1:].sum()
            if a * d > h * b:
                h, d, valid = a, b, []
            if a * d == h * b:
                valid.append(set(js))
        best.append((h, d))
        if k:
            valid = [v for v in valid if any(old.issubset(v) for old in choices[-1])]
        choices.append(valid)
    return best, bool(choices[-1])


@pytest.mark.parametrize("seed", range(56))
def test_exact_frontier(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 4
    gold = rng.integers(1, 8, size=n)

    def draw():
        totals = rng.integers(1, 11, n)
        return np.column_stack([rng.integers(0, np.minimum(gold, totals) + 1), totals, gold])

    x, y = draw(), draw()
    if seed % 8 == 0:
        y = x
    table = envelope(x, y)
    values, exists = brute(x, y)
    for k, (a, b) in enumerate(values):
        assert a * table.denominator[k] == b * table.hits[k]
    result, error = verify_curve(x, y, table)
    assert (result is not None) == exists
    assert (error is None) == exists


@pytest.mark.parametrize("seed", range(55))
def test_schedule(seed):
    rng = np.random.default_rng(1287 + seed)
    n = 2 + seed % 5
    a, b = np.sort(rng.integers(1, n + 1, size=(2, n)), axis=0)
    tasks = list(zip(a, b, strict=True))
    yes = any(
        all(tasks[j][0] <= t <= tasks[j][1] for t, j in enumerate(v, 1))
        for v in permutations(range(n))
    )
    order, err = schedule(a, b)
    if yes:
        assert err is None and set(order) == set(range(n))
        assert np.all(a[order] <= np.arange(1, n + 1))
        assert np.all(b[order] >= np.arange(1, n + 1))
    else:
        assert order is None
        lo, hi, num = err
        assert np.sum((a >= lo) & (b <= hi)) == num > hi - lo + 1


def test_bad_keys_and_repeats():
    a = np.array([[1, 1, 1]])
    with pytest.raises(ValueError):
        envelope(a, a * 2)
    with pytest.raises(ValueError):
        cumulative(a, a, np.array([0, 0]))
    assert schedule(np.array([2, 1]), np.array([1, 2])) == (None, (2, 1, 1))
