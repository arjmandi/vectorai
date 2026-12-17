import itertools
import random

import pytest

from src.crest import combine, curve, dynamic, human, until_twice


def brute(prices, k):
    best = [0] * (k + 1)
    for t in itertools.product(range(3), repeat=len(prices)):
        if sum(z > 0 for z in t) > k:
            continue
        v = sum(r[z - 1] for z, r in zip(t, prices, strict=True) if z)
        d = t.count(2)
        for i in range(d, k + 1):
            best[i] = max(best[i], v)
    return best


@pytest.mark.parametrize("seed", range(140))
def test_offer(seed):
    r = random.Random(seed)
    n = r.randrange(8)
    base = 2**57 if seed % 3 == 0 else 0
    p = [tuple(sorted(r.randrange(21) + base for z in range(2))) for _ in range(n)]
    k = r.randrange(n + 1)
    assert curve(p, k) == dynamic(p, k) == brute(p, k)
    assert curve(p[::-1], k) == curve(p, k)


def test_exchange_and_ties():
    assert curve([(4, 4), (1, 10)], 1) == [4, 10]
    assert curve([(5, 6), (5, 5), (0, 6)], 2) == [10, 11, 12]
    assert curve([(4, 8), (3, 5), (0, 9)], 2) == [7, 13, 17]
    assert curve([], 0) == [0]
    assert until_twice([10, 35, 50, 52], 100, 100) == 2
    assert until_twice([10, 35, 50, 52], 100, 180) == 0
    assert until_twice([10, 35], 100, 100) == -1
    with pytest.raises(ValueError):
        curve([(2, 1)], 1)
    with pytest.raises(ValueError):
        curve([], 1)
    with pytest.raises(ValueError):
        combine([[0, 1, 3]])


@pytest.mark.parametrize("seed", range(125))
def test_merge(seed):
    r = random.Random(seed)
    series = []
    for _ in range(3):
        n = r.randrange(8)
        x = [(r.randrange(21), r.randrange(21, 46)) for j in range(n)]
        k = r.randrange(n + 1)
        series.append(curve(x, k))
    z = combine(series)
    expected = [0] * len(z)
    for alt in itertools.product(*(list(enumerate(x)) for x in series)):
        n = sum(t for t, x in alt)
        expected[n] = max(expected[n], sum(x for t, x in alt))
    assert z == expected


@pytest.mark.parametrize("seed", range(150))
def test_human(seed):
    r = random.Random(seed)
    n = r.randrange(10)
    p = [(r.choice([0, 1, 6, 8, 16, None]), bool(r.randrange(2))) for i in range(n)]
    a = r.randrange(n + 1)
    b = r.randrange(n + 1)
    resp = human(p, a, b)
    costs = []
    for x in itertools.product((0, 1), repeat=n):
        if sum(x) < a or sum(i * h for i, (fee, h) in zip(x, p, strict=True)) < b:
            continue
        if any(i and fee is None for i, (fee, h) in zip(x, p, strict=True)):
            continue
        costs.append(sum(fee for i, (fee, h) in zip(x, p, strict=True) if i))
    if costs:
        assert resp["correct"] >= a and resp["hard"] >= b
        assert min(costs) == resp["hard_fee"] + resp["rest_fee"]
    else:
        assert resp is None
