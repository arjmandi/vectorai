from fractions import Fraction

import numpy as np
import pytest

from src.price_path import LIMIT, ordered, theorem_set
from src.price_rounds import compulsory, execute


@pytest.mark.parametrize("seed", range(145))
def test_excess_bound_and_no_leakage(seed):
    r = np.random.default_rng(seed)
    n = r.integers(1, 23)
    k = r.integers(1, n + 1)
    c = r.integers(0, 18, n)
    truth = r.integers(-15, 10, n)
    cost = r.integers(1, 200, n)
    prior = r.integers(-40, 40, n)
    known = r.random(n) < 0.2
    low = truth - r.integers(0, 12, n)
    high = truth + r.integers(0, 12, n)
    low[known] = high[known] = truth[known]
    min_set = theorem_set(low, high, truth, c, k)
    mandatory = known.copy()
    mandatory[min_set] = True
    minimum = int(cost[mandatory].sum())
    for method, extra in [
        ("none", 0),
        ("geometric", 0),
        ("fixed", 32),
        ("all", 0),
        ("refund", 0),
        ("refund", 5),
        ("refund", 25),
        ("refund", 200),
        ("once", 25),
    ]:
        seen = known.copy()

        def oracle(idx, seen=seen):
            assert not seen[idx].any()
            assert np.all(low[idx] < high[idx])
            seen[idx] = True
            return truth[idx]

        result = execute(low, high, c, k, known, cost, prior, oracle, method, extra)
        assert np.array_equal(seen, result.paid)
        assert sum(result.batches) == seen.sum()
        assert np.all(result.paid[mandatory])
        assert np.all(mandatory[result.necessary])
        if method in ("refund", "once", "none"):
            assert result.charge(cost) * 100 <= (100 + extra) * minimum
        for p in (0, 1, Fraction(1, 7)):
            ids, a = result.plan.open(p)
            assert np.array_equal(ids, ordered(truth, c, k, p))
            assert np.array_equal(a, truth[ids])


@pytest.mark.parametrize("seed", range(60))
def test_endpoint_credit_is_sound(seed):
    rng = np.random.default_rng(seed + 981)
    n = rng.integers(3, 28)
    k = rng.integers(1, n + 1)
    c = rng.integers(0, LIMIT + 1, n)
    truth = rng.integers(-LIMIT, LIMIT + 1, n)
    high = np.maximum(truth, rng.integers(0, LIMIT + 1, n))
    optimistic = np.where(rng.random(n) < 0.5, high, truth)
    mask = compulsory(high, optimistic, c, k)
    for i in range(n):
        temp = optimistic.copy()
        temp[i] = high[i]
        check = any(i in ordered(temp, c, k, p) for p in (0, 1))
        assert mask[i] == check
        if check:
            temp = truth.copy()
            temp[i] = high[i]
            assert any(i in ordered(temp, c, k, p) for p in (0, 1))


def test_bad_calls():
    args = ([0], [1], [2], 1, [False], [1], [1], lambda i: [2])
    with pytest.raises(ValueError):
        execute(*args)
    with pytest.raises(ValueError):
        execute(*args, mode="bad")
    with pytest.raises(ValueError):
        execute(*args, extra=-1)
    with pytest.raises(ValueError):
        execute(*args[:4], [True], *args[5:])
    with pytest.raises(ValueError):
        execute(*args[:5], [0], *args[6:])
