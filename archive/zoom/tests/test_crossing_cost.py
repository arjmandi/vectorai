from fractions import Fraction

import numpy as np
import pytest

from src.beacon_field import ordered
from src.beacon_panel import build
from src.beacon_stats import column_totals
from src.crossing import DEPTH, predetermined, summarise
from src.crossing_cost import breakdown, fixed, parts, shifts
from tests.test_beacon_field import model, sample


def setup(seed):
    y, z, d, a, b = sample(seed, 230)
    ledger = build(y, z, d.astype("f").astype(float), a, b)
    return y, z, a, ledger


def test_recover():
    y, z, a, ledger = setup(25)
    est = model(y)
    table = {}
    exact = []
    for key in DEPTH:
        order, num = key.split("_")
        act = predetermined(z, ordered(y, est, order), int(num))
        _, table[key] = summarise("x", key, ledger, act)
        exact.append(column_totals(ledger, act.mask))
    assert fixed(table, "x")["entries"] == exact
    table[DEPTH[1]].pop()
    with pytest.raises(ValueError):
        fixed(table, "x")


def test_accounting():
    rows = []
    for k, j in enumerate((2, 6)):
        y, z, source, ledger = setup(k)
        lab = ["first", "second"][k]
        act = predetermined(z, np.tile(np.arange(8), (ledger.n, 1)), j)
        groups = breakdown(lab, ledger, source, act)
        both = groups[-2:]
        assert both[0]["unsuccessful"] == j * both[0]["n"]
        assert both[1]["paid_source"] == source[:, :j].sum()
        assert both[1]["after"] == sum((j - 1 - pos) * source[:, pos].sum() for pos in range(j))
        assert np.isclose(sum(g["oracle_f1"] for g in both), ledger.f1.max(1).sum())
        rows += groups
    counter = {"first": 230, "second": 230}
    for split in ("two", "five"):
        a = [r for r in shifts(rows, counter) if r["split"] == split]
        assert np.isclose(sum(r["total"] for r in a), 4)
    rows[0]["reads"] += 1
    with pytest.raises(ValueError):
        shifts(rows, counter)


def test_symmetry():
    a, b, c, d = Fraction(1, 3), Fraction(3, 8), Fraction(4), Fraction(8, 3)
    mix, work, total = parts(a, b, c, d)
    assert total == mix + work == b * d - a * c
    assert parts(b, a, d, c) == (-mix, -work, -total)
    assert parts(a, a, c, d)[0] == parts(a, b, c, c)[1] == 0
    with pytest.raises(ValueError):
        parts(0, b, c, d)
