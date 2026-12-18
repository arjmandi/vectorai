import random
from collections import Counter
from itertools import product
from math import lcm

import pytest

from experiments.verbena_exhaust import all_paths, level_cases, sets
from src.verbena import CAP, UNIT, atoms, dice, oracle, scores, solver


def test_slots_keep_repetitions_and_all_denominators_are_exact():
    code = {}
    rows = [(), ("to", "go"), ("yes", "yes"), ("go", "to", "go"), tuple("abab") * 9]
    for x, y in product(rows, repeat=2):
        a, b = atoms(x, code), atoms(y, code)
        z = sum((Counter(x[:CAP]) & Counter(y[:CAP])).values())
        assert dice(a, b) * max(1, len(a) + len(b)) == 2 * z * UNIT
    assert UNIT == lcm(*range(1, 33))


def test_small_uncertainty_bounds_and_coupled_alternatives():
    info = level_cases([2, 4, 1], 2)
    assert info["histories"] == 124
    assert info["strict"] > 0 and info["reduced"] > 0
    q = all_paths([[1, 3], [2, 1], [4, 2]], sets(2, 1), [(3, 9), (10, 9), (0, 14), (15, 15)])
    assert q["graphs"] == 3 and q["histories"] == 3 * 4096
    assert q["early"] > 0 and q["improved"] > 0 and q["ties"] > 0 and q["undeliverable"] > 0


def test_ties_with_different_weights_and_very_large_sums():
    rng = random.Random(938772)
    for _ in range(220):
        weights = []
        values = []
        for n in (3, 5, 4):
            t = rng.sample(range(1, 220), n - 1)
            u = [0] + sorted(t) + [220]
            weights.append([b - a for a, b in zip(u, u[1:], strict=False)])
            values.append([rng.sample(range(19), rng.randrange(17)) for _ in range(n)])
        edges = [
            [[bool(rng.randrange(2)) for _ in b] for _ in a]
            for a, b in zip(weights, weights[1:], strict=False)
        ]
        edges[0][0][0] = edges[1][0][0] = True
        obj = solver(weights, edges)
        expected = oracle(values, weights, edges)
        order = [(h, i) for h, row in enumerate(weights) for i in range(len(row))]
        rng.shuffle(order)
        for h, j in order:
            obj.observe(h, j, values[h][j])
            for exact in (True, False):
                z = obj.status(exact)
                if z[0]:
                    assert expected == tuple(z[1])
        assert z[0]
        for h, j in enumerate(expected):
            calc, upper = obj.bounds(h, j, True)
            assert calc == scores(values[h], weights[h])
            assert upper == [v - calc[j] for v in calc]


def test_empty_values_and_isolation():
    edges = ([[1, 0], [0, 0]], [[1, 0], [1, 1]])
    x = solver([[1, 3]] * 3, edges)
    for h in range(3):
        x.observe(h, 0, [])
    assert x.status(True)[0]
    with pytest.raises(ValueError):
        x.observe(0, 0, [1])
    with pytest.raises(ValueError):
        x.observe(1, 1, [1, 1])
    with pytest.raises(ValueError):
        x.observe(2, 1, [-1])
    with pytest.raises(ValueError):
        x.bounds(1, 1, True)
    with pytest.raises(ValueError):
        solver([[1, 220]] * 3, edges)
    with pytest.raises(ValueError):
        solver([[1, 1]] * 3, edges, 17)
    with pytest.raises(ValueError):
        solver([[1, 1]] * 3, (edges[0], [[0, 0], [1, 1]]))
