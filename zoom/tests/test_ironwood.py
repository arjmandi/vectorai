from itertools import product

import numpy as np

from src.ironwood import INF, partition, price, runs, singles, solve, words


def test_singleton_direction_and_roundtrip():
    assert singles([1, 1, 0], [0] * 3, [0, 0, 2]) == (1, 2, 2)
    assert singles([1, 1, 0], [0] * 3, [1, 1, 3]) is None
    s = frozenset([1, 2, 5, 6, 7, 10])
    assert runs(s) == ((1, 3), (5, 8), (10, 11)) and words(runs(s)) == s


def brute(initial, atoms, target, level, limits):
    best = INF
    # Free all release dates, even before the original arrival, for a stronger test.
    for activation in product(range(4), repeat=len(atoms)):
        if any(activation[j] > level for j, x in enumerate(atoms) if target & x):
            continue
        y = [set().union(*(x for j, x in enumerate(atoms) if activation[j] <= t)) for t in range(3)]
        if all(len(x) <= cap for x, cap in zip(y, limits, strict=True)):
            best = min(best, max(len(b - x) for b, x in zip(initial, y, strict=True)))
    return best


def test_replacement_price_matches_unrestricted_nested_exhaustion():
    rng = np.random.default_rng(5504)
    for _ in range(155):
        start = np.r_[0, np.cumsum(rng.integers(1, 5, int(rng.integers(2, 6))))]
        groups = [frozenset(range(a, b)) for a, b in zip(start[:-1], start[1:], strict=True)]
        r = rng.integers(0, 4, len(groups))
        original = tuple(
            frozenset().union(*(x for i, x in enumerate(groups) if r[i] <= t)) for t in range(3)
        )
        cap = tuple(
            np.maximum.accumulate(np.array(list(map(len, original))) + rng.integers(0, 3, 3))
        )
        u = int(rng.integers(len(groups)))
        target = frozenset().union(*groups[u : int(rng.integers(u + 1, len(groups) + 1))])
        atoms = [(r[j], a) for j, a in enumerate(groups) if r[j] < 3]
        for t in range(3):
            v = price(original, atoms, target, t, cap)
            assert v.price == brute(original, groups, target, t, cap)
            assert v.optimistic <= v.price


def test_a_later_capacity_can_force_earlier_replacement():
    b = tuple(map(frozenset, ([0], [0, 1, 2], [0, 1, 2, 3])))
    q = solve(b, [(5, 7, 0)], None, (3, 3, 4))
    assert q[0].price == 2 and q[0].path[0] == {0, 5, 6}
    z = solve((frozenset({0, 1}), *b[1:]), [(5, 8, 0)], None, (2, 3, 4))
    assert z[2].price == 3 and len(z[2].path[0]) <= 1
    assert solve(b, [], None, (3, 3, 4))[2].price == INF
    assert solve(b, [(5, 7, 0), (0, 1, 0)], None, (3, 3, 4))[0].price == 0
    assert len(partition(b, None)) == 4
