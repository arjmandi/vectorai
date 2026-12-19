from fractions import Fraction
from itertools import combinations, product
from math import comb

import numpy as np
import pytest

from src.curtain import DELTA, Floor, cap, partition, rational, schedule


@pytest.mark.parametrize("n", range(1, 11))
@pytest.mark.parametrize("k", range(1, 12))
def test_lottery(n, k):
    v = cap(n, k)
    if n < k:
        assert v == n
        return
    lo = int(v)
    rho = v - lo
    before = Fraction(0)
    mean = Fraction(0)
    for count, p in [(lo, 1 - rho), (lo + 1, rho)]:
        for group in combinations(range(n), count):
            q = p / comb(n, count)
            mean += q * count
            before += q * (len(set(range(k)) & set(group)) == k)
    assert mean == v and before == DELTA
    assert Fraction(comb(lo, k), comb(n, k)) <= DELTA
    assert Fraction(comb(lo + 1, k), comb(n, k)) > DELTA


@pytest.mark.parametrize("seed", range(27))
def test_partition(seed):
    r = np.random.default_rng(seed)
    n = 8
    nums = tuple(map(int, r.integers(0, 200, n).cumsum()))
    orders = tuple(map(int, r.integers(1, 5, n).cumsum()))
    got = partition(nums, orders)
    vals = []
    for keep in product([0, 1], repeat=n - 1):
        prev = 0
        total = Fraction(0)
        for i, k in enumerate((*keep, 1)):
            if k:
                total += cap(nums[i] - prev, orders[i])
                prev = nums[i]
        vals.append(total)
    assert got == min(vals)


@pytest.mark.parametrize("seed", range(25))
def test_weighted(seed):
    r = np.random.default_rng(seed)
    n = 540
    ranks = r.integers(1, 9, n).astype(np.uint8)
    d = r.integers(1, 9, n)
    for c in ("overall", "final", "prefix"):
        study = Floor(ranks, d, c)
        v, win, menu = study.evaluate()
        assert len(menu) == (8 if c == "overall" else 36)
        assert v >= int(d.sum())
        assert v == max(max(p.lower for p in menu), int(d.sum()))
        assert win.lower == max(p.lower for p in menu)
        assert v <= 8 * n
        assert Fraction(*[int(s, 16) for s in rational(v).split("/")]) == v
        # A simultaneous valid service can, with probability 0.05, try the earliest offer on all.
        assert v <= (1 - DELTA) * 8 * n + DELTA * int(d.sum())
    assert Floor(ranks, np.full(n, 8), "prefix").evaluate()[0] == 8 * n


@pytest.mark.parametrize("n", [1, 2, 10, 19, 100, 209, 2741])
def test_all_easy(n):
    v = Floor(np.ones(n, int), np.ones(n, int), "prefix").evaluate()[0]
    assert v == n * (8 - 7 * DELTA)


def test_late_cut():
    flags = np.ones(315, bool)
    assert schedule(flags, "prefix").k == (1, 2, 3, 4)
    assert list(schedule(flags, "prefix").ends) == [17, 36, 55, 314]
    assert list(schedule(flags, "prefix", 5, True).ends) == [18, 38, 58, 314]
    assert schedule(flags, "final").k == (4,)
    assert schedule(flags, "overall").k == (4,)


def test_private_last_score():
    # Exhaustively flip arbitrary subsets. A policy that skips the last check at a fixed
    # subset, using a correlated uniform lottery, must satisfy the bound on easy inputs.
    n = 6
    pos = range(n)
    subsets = [set(v) for j in range(n + 1) for v in combinations(pos, j)]
    policies = [(set(), 1 - DELTA)] + [(s, DELTA / len(subsets)) for s in subsets]
    for altered in subsets:
        fail = sum(p for early, p in policies if early & altered)
        assert fail <= DELTA
    expected = sum(p * (8 * n - 7 * len(early)) for early, p in policies)
    assert expected >= Floor(np.ones(n, int), np.ones(n, int), "prefix").evaluate()[0]


def test_inputs():
    with pytest.raises(ValueError):
        cap(1, 0)
    with pytest.raises(ValueError):
        partition((2, 1), (1, 3))
    with pytest.raises(ValueError):
        partition((0, 2), (4, 4))
    with pytest.raises(ValueError):
        schedule(np.ones(10, bool), "prefix", 0)
    with pytest.raises(ValueError):
        Floor(np.ones(3, int), np.zeros(3, int), "overall")
    with pytest.raises(ValueError):
        Floor(np.ones(3, int), np.ones(3, int), "overall").price(1, 1)
