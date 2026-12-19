from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from src.title_offset import PAIRS, decisions, integer_table, perturbation, solve, tighten


def valid_subset(table, labels, keep, rule):
    # Independent reference on the original fractions, using exact strict/weak paths.
    d = [[None if i != j else (Fraction(0), 0) for j in range(4)] for i in range(4)]
    for i, a in enumerate(labels):
        if not keep[i]:
            continue
        for b in range(4):
            candidate = (table[i][a] - table[i][b], -int(rule == "first" and b < a))
            d[a][b] = candidate if d[a][b] is None else min(d[a][b], candidate)
    for k, i, j in product(range(4), repeat=3):
        if d[i][k] is None or d[k][j] is None:
            continue
        x, y = d[i][k], d[k][j]
        route = (x[0] + y[0], x[1] + y[1])
        d[i][j] = route if d[i][j] is None else min(d[i][j], route)
    return all(d[i][i] >= (0, 0) for i in range(4))


def brute(raw, labels, lengths, rule):
    table = [
        [Fraction(float(x)) / int(n) for x in row] for row, n in zip(raw, lengths, strict=True)
    ]
    best = 0
    for keep in product((1, 0), repeat=len(table)):
        if sum(keep) > best and valid_subset(table, labels, keep, rule):
            best = sum(keep)
    return best


@pytest.mark.parametrize("rule", ["favor", "first"])
def test_all_subsets_and_strict_paths(rule):
    rng = np.random.default_rng(9074)
    for trial in range(20):
        labels = rng.permutation([0, 1, 1, 2, 2, 3, 0, 3])
        raw = (
            rng.integers(-2, 3, (len(labels), 4)).astype("d")
            if trial % 3
            else rng.normal(size=(len(labels), 4))
        )
        lengths = rng.integers(1, 6, len(labels))
        units, table = integer_table(raw, labels, lengths)
        assert units % 4 == 0
        result = solve(table, labels, rule)
        assert result["correct"] == brute(raw, labels, lengths, rule)
        assert result["correct"] == decisions(table, labels, result["offsets"], rule)


def test_ties_and_cycle_needing_slack():
    label = np.arange(4)
    zero = np.zeros((4, 4))
    _, vals = integer_table(zero, label, label * 0 + 1)
    assert solve(vals, label, "favor")["correct"] == 4
    assert solve(vals, label, "first")["correct"] == 1
    # Four edges form a cycle of total capacity one before expansion. Three are strict.
    table = -5 * np.ones((4, 4))
    for j in range(4):
        table[j, j] = 0
        table[j, (j - 1) % 4] = -1 if j == 0 else 0
    _, vals = integer_table(table, label, label * 0 + 1)
    assert solve(vals, label, "first")["correct"] == 4
    table[0, 3] = 0
    _, vals = integer_table(table, label, label * 0 + 1)
    assert solve(vals, label, "first")["correct"] == 3
    assert solve(vals, label, "favor")["correct"] == 4


def test_stability_bound_with_ties_and_reversal():
    labels = np.arange(4)
    raw = -np.eye(4)
    units, data = integer_table(raw, labels, labels * 0 + 1)
    result = perturbation(data, labels, 4)
    assert result["four_epsilon"] == 2 * units
    assert result["at"] == 4 and result["below"] == result["floor"] == 1
    assert perturbation(data, labels, 1)["four_epsilon"] == 0


def test_shortest_paths_and_branch_bounds():
    z = [[10 if a != b else 0 for b in range(4)] for a in range(4)]
    for a, b, v in [(3, 0, -2), (0, 1, 1), (1, 2, -3)]:
        z = tighten(z, a, b, v)
    assert z[3][2] == -4
    assert all(z[a][b] >= -z[b][a] for a, b in PAIRS)
    with pytest.raises(ValueError):
        tighten(z, 2, 3, 3)
