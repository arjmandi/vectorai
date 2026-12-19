from collections import Counter

import numpy as np
import pytest

from experiments.defer_live import orders
from experiments.spruce_live import ADAPT, BEFORE, board
from experiments.spruce_live_report import compare_time, control


def test_order():
    options = board()
    assert len(options) == 12
    a = list(orders(list(range(60)), options))
    assert sorted(k for k, _ in a) == list(range(60))
    for k in options:
        assert Counter(s.index(k) for _, s in a) == {j: 5 for j in range(12)}
    for k in ADAPT:
        assert options[k] == options[BEFORE + k]


def data():
    names = [*ADAPT, "fixed0", "fixed1", "fixed2"]
    draws = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    bills = {"seconds": np.tile([1.25, 2.0, 1.0, 2.0, 3.0], (2, 1))}
    bills["neural"] = bills["seconds"] * 0.8
    hits = np.tile([200.0, 225.0, 100.0, 200.0, 300.0], (3, 1))
    return names, draws, hits, bills


def test_feasible_targets():
    names, d, h, b = data()
    limits = control(names, d, h, b, np.full(3, 246.0), np.full(3, 254.0))
    a, z, c, _ = limits["limits"]
    assert a["control"] == "fixed1" and a["required"] == 200
    assert a["ratio"] == pytest.approx(1.6) and a["ceiling"] == pytest.approx(2)
    assert a["qualifies"] == z["qualifies"] == 1 and not a["sample"]
    assert c["control"] == "fixed2" and not c["qualifies"]
    values = compare_time(names, d, h, b)
    assert values[0]["mixed_hits"] == 125 and values[1]["mixed_hits"] == 200
    assert values[0]["same_hits"] == 4 and values[1]["same_hits"] == 4.5
    assert values[0]["share"] == 0.25


def test_unqualified_controls():
    names, d, h, b = data()
    x = control(names, d, h, b, np.full(3, 400.0), np.full(3, 470.0))
    assert x["limits"][0]["ratio"] is None and x["limits"][0]["ratio_n"] == 0
    assert x["prices"][0]["required"] is None
    b["seconds"][:, 0] = 0.5
    h[:, 0] = 500
    a = compare_time(names, d, h, b)[0]
    assert a["mixed_hits"] is None and a["same_hits"] is None
