from itertools import product

import numpy as np
import pytest

from src.xp_budget import QUANTUM, development, gains, labels, optimize, recheck, select, variants


def exhaustive(cost, reward, required, limit):
    feasible = [
        (sum(r * m for r, m in zip(reward, mask, strict=True)), mask)
        for mask in product((False, True), repeat=len(cost))
        if sum(w * m for w, m in zip(cost, mask, strict=True)) <= limit
        and all(
            (not seen or keep) and (not keep or x)
            for seen, keep, x in zip(required, mask, reward, strict=True)
        )
    ]
    return max(feasible)[1]


def test_suffix_order_from_enumeration():
    rng = np.random.default_rng(1284)
    for n in range(1, 9):
        cost = rng.integers(1, 10, n)
        for budget in (0, 9, 20, 32):
            values = rng.integers(0, 4, (5, n))
            compulsory = (rng.uniform(size=(5, n)) < 0.3) & (values > 0)
            compulsory[compulsory @ cost > budget] = False
            keep = optimize(cost, values, compulsory, budget)
            other = [
                exhaustive(cost.tolist(), v.tolist(), p.tolist(), budget)
                for v, p in zip(values, compulsory, strict=True)
            ]
            assert np.array_equal(keep, other)


def test_ties_zeroes_and_growing_views():
    cost = np.array([4, 1, 1, 1, 1])
    score = np.array([[4, 1, 1, 1, 1], [0, 2, 2, 1, 1], [0] * 5])
    blank = np.zeros_like(score, bool)
    m = optimize(cost, score, blank, 4)
    assert m.tolist() == [[1, 0, 0, 0, 0], [0, 1, 1, 1, 1], [0, 0, 0, 0, 0]]
    with pytest.raises(ValueError):
        optimize(cost, score, ~blank, 10)
    with pytest.raises(ValueError):
        optimize(cost, score, m, 2)
    lengths = np.array([48, 102, 105, 6, 9, 226], dtype="i4")
    x = np.array([[1, 4, 5, 0, 0, 50], [0, 0, 0, 0, 0, 0]])
    a = select(lengths, x)
    assert a[0, 1].tolist() == [1, 0, 0, 0, 0, 0]
    assert a[2, 1].tolist() == [0, 0, 1, 0, 0, 0]
    assert recheck(lengths, x, a)
    rng = np.random.default_rng(83)
    for n in (4, 8, 17, 40):
        v = rng.integers(0, 6, (5, n))
        w = rng.integers(1, 70, n)
        assert recheck(w, v, select(w, v))


def test_pooled_gain_order_and_projected_character_mass():
    rank = np.zeros(5)
    lengths = np.array([3, 5, 2])
    ix = np.array([0, 2, 4])
    a = np.zeros((5, 3, 5))
    a[0, 0, 0] = 0.25
    a[1, 0, 0] = 0.5
    a[2, 1, 1] = 1e-19
    a[4, 2, 3] = 2.5 / QUANTUM
    g = gains(a, lengths, rank, ix, True)
    assert g.shape == (32, 3)
    assert g[0, 0] == 3 * QUANTUM // 4
    assert g[1, 0] == QUANTUM // 2
    assert g[2, 0] == int(round(0.75 * QUANTUM / 5))
    assert g[3, 0] == 9 * QUANTUM // 4
    assert g[6, 1] == 1
    assert g[18, 2] == 2 and g[19, 2] == 1 and g[21, 2] == 5
    assert g[-1, 2] == round(2 * QUANTUM / 5)
    assert variants(True)[19] == "native10_unit_prior"
    assert len(labels(False)) == 24
    assert labels(False)[13] == "independent__prob_length_flat"


def test_development_rule_keeps_controls_out():
    counts = np.zeros((24, 3), int)
    counts[[10, 11, 22, 23]] = 100
    counts[0] = [3, 0, 5]
    counts[1:3] = [3, 2, 3]
    counts[18] = [1, 2, 2]
    counts[19] = [0, 5, 1]
    assert development(counts, False) == (1, 19)
