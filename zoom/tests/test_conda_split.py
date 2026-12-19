from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from src.conda_split import METRICS, describe, mapping, rates, uncertainty, weight_bounds


def test_weight_bound_attained():
    for sizes in ([2, 3, 7, 9, 10], [3] * 5, [1, 7, 15]):
        cap = weight_bounds(sizes)
        panel = np.array([p for p in product(*[[0, n] for n in sizes])]).T
        a, b, d, c, gap = rates(panel, sizes)
        assert (
            cap
            == gap
            == max(abs(Fraction(x, d) - Fraction(y, c)) for x, y in zip(a, b, strict=True))
        )
    with pytest.raises(ValueError):
        weight_bounds([1, 0, 1])


def test_pairing_order_and_corruption():
    items = [
        dict(SampleID=i, PassageID=i, QuestionID=i, sentence1="p", sentence2=i, label=i % 2)
        for i in range(5)
    ]
    groups = [[dict(t)] for t in items[::-1]]
    folds, ledger = mapping(items, groups)
    assert folds.tolist() == [5, 4, 3, 2, 1] and sum(t["items"] for t in ledger) == 5
    groups[0][0]["label"] = 777
    with pytest.raises(ValueError):
        mapping(items, groups)


def test_report_and_passage_weights():
    n = 25
    slots = np.repeat(np.arange(1, 6), n // 5)
    counts = np.ones((n, len(METRICS)), int)
    values = np.zeros((n, 3, 4, len(METRICS)), int)
    values[:, 0, 0] = 1
    values[:5, 2, 1] = 1
    m = {"gradient": [0], "direct": [1], "previous": [1, 2, 3]}
    data = describe(slots, counts, values, list("abcd"), m)
    assert len(data["bound"]) == 6 and all(t["bound_pp"] == 0 for t in data["bound"])
    assert all(t["pooled_pct"] == t["equal_pct"] for t in data["totals"])
    out = uncertainty(slots, counts, values[:, :, :2], 50)
    assert len(out) == 108
    for r in out:
        if r["width"] == 48:
            assert r["delta_pp"] == 100 and r["low_three"] == 100
        if r["fold"] == 0 and r["width"] == 224:
            assert r["delta_pp"] == -20


def test_reselect_maxima_exactly():
    n = [500, 1, 1, 1, 1]
    x = np.array([[501, 0], [0, 1], [0, 1], [0, 1], [0, 1]])
    with pytest.raises(ValueError):
        rates(x, n)
    x[0, 0] = 500
    a, b, d, c, cap = rates(x, n)
    assert a.argmax() == 0 and b.argmax() == 1
    assert abs(Fraction(max(a), d) - Fraction(max(b), c)) <= cap
