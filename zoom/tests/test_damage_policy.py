from fractions import Fraction
from itertools import product

import pytest

from src.damage import f1, loss
from src.damage_policy import (
    TOLERANCE,
    choices,
    diagnostic,
    edges,
    orders,
    pattern,
    relatives,
    similarity,
)


def test_chains():
    for panel, a, b, c in [("given", 24, 32, 65), ("found", 1, 2, 3)]:
        seq = orders(panel)
        assert len(seq) == a
        assert len(edges(panel)) == b
        assert len(relatives(panel)) == c
        assert len(set(seq)) == a
        for row in seq:
            for i, j in zip(row[:-1], row[1:], strict=True):
                assert (i, j) in edges(panel)
    assert orders("book") == [(1, 3, 7, 15)]
    with pytest.raises(ValueError):
        orders("future")
    with pytest.raises(ValueError):
        choices([1, 1], {}, None, None)


def test_online():
    seq = orders("book")[0]
    for v in product(["", "b", "abc", "bcd", "bce"], repeat=4):
        x = dict(zip(seq, v, strict=True))
        grants = {i: not bool(y) for i, y in x.items()}
        risk = {(i, j): loss(x[i], x[j]) for i, j in product(seq, repeat=2)}
        sim = similarity(x, [(i, j) for i in seq for j in seq if i < j])
        selected = choices(seq, grants, risk, sim)
        for k in range(1, len(seq)):
            early = choices(seq[:k], grants, risk, sim)
            assert all(early[i] == z[:k] for i, z in selected.items())
        grade = {k: f1(y, "cbe") for k, y in x.items()}
        for rule, history in selected.items():
            cap = TOLERANCE.get(rule)
            z = pattern(seq, history, grade, risk, x, cap)
            if rule.startswith("past_"):
                assert not z["violated"] and not z["excess"]
        h = diagnostic(seq, grade)
        assert pattern(seq, h, grade, risk, x)["regret"] == 0


def test_controlled_loss():
    x = ["abcd", "abce", "abfe"]
    d = {(i, j): loss(a, b) for i, a in enumerate(x) for j, b in enumerate(x)}
    grades = [f1(z, "cd") for z in x]
    h = pattern([0, 1, 2], [0, 1, 2], grades, d, x, Fraction(2, 5))
    assert h["violated"] == h["excess"] == 1
    with pytest.raises(ValueError):
        pattern([0, 1, 2], [0, 2, 2], grades, d, x)
