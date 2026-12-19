from itertools import permutations, product
from random import Random

import pytest

from src.prefix_order import Reveals, common


def orders(row):
    return [sum(x, ()) for x in product(*(permutations(sorted(s)) for s in row))]


def brute(d):
    serial = movable = 0
    for paths in product(*map(orders, d.rows)):
        serial = max(serial, d.gain(paths))
        # Count each distinct whole-block prefix once over all levels.
        trie = {row[: i + 1] for row in paths for i in range(len(row))}
        cost = d.price(p[-1] for p in trie)
        assert d.sorted_gain(paths) == d.base - cost
        movable = max(movable, d.base - cost)
    return serial, movable


@pytest.mark.parametrize("seed", range(200))
def test_all_orders(seed):
    r = Random(seed)
    n = r.randint(1, 5)
    labels = list(range(6))
    rows = []
    for _ in range(n):
        items = r.sample(labels, r.randint(0, 4))
        letters = [[], [], []]
        for x in items:
            choices = [i for i in range(3) if len(letters[i]) < 2]
            letters[r.choice(choices)].append(x)
        rows.append(letters)
    d = Reveals(rows, [r.randint(1, 40) for _ in labels])
    fixed, free = brute(d)
    f = d.consecutive()
    assert f.saved == fixed <= f.upper
    assert fixed >= d.gain(d.natural())
    assert fixed >= d.gain(d.natural(True, True))
    assert fixed <= free
    exact = d.movable()
    assert exact.saved == free <= exact.upper
    assert exact.exact
    approximate = d.movable(0)
    assert approximate.saved <= free <= approximate.upper
    assert 2 * approximate.saved >= free
    if approximate.exact:
        assert approximate.saved == free


def test_serial_bound_unattainable():
    r = Reveals([[[0]], [[0, 1]], [[1]]], [2, 3])
    f = r.consecutive()
    assert f.upper == 5 and f.saved == 3
    assert r.movable().saved == 3


def test_late_credit():
    # The next user's earliest level is a real stopping position.
    d = Reveals([[[2], [3]], [[2], [3]]], [0, 0, 10, 20])
    assert d.consecutive().saved == 10 and d.movable().saved == 30
    d = Reveals([[[2], [3]], [[2, 3], []]], [0, 0, 10, 20])
    assert d.consecutive().saved == 30


def test_incompatible_orders():
    d = Reveals([[[1], [2, 3]], [[2], [1, 3]]], [0, 1, 7, 90])
    assert common(d.rows) == ()
    assert d.movable().upper == d.consecutive().upper == 0
    r = Reveals([[[2, 1], [3]], [[2], [3, 1]]], [0, 1, 7, 90])
    assert common(r.rows) == (2, 1, 3)
    assert r.movable().saved == 98 and r.consecutive().saved == 7
    z = Reveals([[[0], [2], [1]], [[0], [1], [2]]], [10, 10, 10])
    assert common(z.rows) == (0,)


def test_integrity():
    with pytest.raises(ValueError):
        Reveals([], [])
    with pytest.raises(ValueError):
        Reveals([[[1], [1]]], [1, 1])
    with pytest.raises(ValueError):
        Reveals([[[0]]], [0])
    x = Reveals([[[0], [1]]], [1, 1])
    for paths in ([], [(1, 0)], [(0, 1, 1)]):
        with pytest.raises(ValueError):
            x.check(paths)
    with pytest.raises(ValueError):
        x.movable(-1)
    with pytest.raises(ValueError):
        x.gain(x.natural(), order=[])
    with pytest.raises(ValueError):
        common([])
