import numpy as np
import pytest

from experiments.defer_live_grade import inspect_current
from experiments.defer_live_report import choose_best, compare
from experiments.defer_report import band, div
from experiments.defer_val import priority
from src.defer import Policy


def test_reselection_is_paired_uses_two_references_and_keeps_empty_cells():
    hit = np.array([[999, 982, 991], [1000, 981, 991], [1000, 940, 920], [1000, 940, 920]])
    t = np.array([[0.5, 1, 2], [0.6, 1, 2], [0.7, 1, 2], [0.8, 1, 2]])
    base = np.array([1036, 1011, 1000, 949])
    full = np.array([990, 1036, 999, 970])
    who, allowed = choose_best(hit, t, [False, True, True], base, full)
    assert who.tolist() == [1, 2, -1, 1]
    assert allowed[0, 1] and not allowed[1, 1]
    ratios = compare(t, who, 0, None)
    assert np.isnan(ratios[2]) and ratios[0] == 2
    r = band("speed", ratios)
    assert r["speed_n"] == 2 and r["speed_low"] >= 1.25
    assert np.allclose(compare(t, who, 0, 1), t[:, 1] / t[:, 0])


def test_undefined_ratios_are_marked():
    a = div(np.array([1.0, 0.0, 4.0]), np.array([0.0, 0.0, 2.0]))
    assert np.isnan(a[:2]).all() and a[2] == 2.0
    r = band("r", a[:2])
    assert r["r"] is r["r_low"] is r["r_high"] is None
    assert r["r_n"] == 0


def test_frozen_priority_rules():
    first = dict(pass_quality=1, hits=700, tokens=100, rounds=20, minimum=1, maximum=8, step=5)
    assert priority(first) < priority(first | dict(hits=701, tokens=101))
    assert priority(first) < priority(first | dict(pass_quality=0, tokens=10))
    assert priority(first) > priority(first | dict(hits=701))
    assert priority(first | dict(pass_quality=0)) < priority(
        first | dict(pass_quality=0, hits=699, tokens=50)
    )


def test_ledger_rejects_an_unpaid_disclosure():
    policy = Policy("second", 1, 8, 2)
    x = np.zeros((1, 32), "i2")
    x[0, :3] = [1, 2, 2]
    symbols = np.zeros_like(x)
    symbols[0, 0] = 1
    symbols[0, 3] = 2
    bill = np.zeros((1, 32, 2), "i4")
    bill[0, :3] = [100, 1]
    stats = dict(
        questions=1,
        method=policy.name,
        rounds=2,
        pairs=3,
        tokens=300,
        padded=384,
        calls=3,
        batches=2,
        solves=3,
        waves=2,
        reply=1,
        syntax=1,
    )
    item = dict(history=x, expanded=symbols, work=bill)
    inspect_current(item, stats, policy)
    with pytest.raises(ValueError):
        inspect_current(item, stats | {"reply": 2}, policy)
    with pytest.raises(ValueError):
        inspect_current(item, stats | {"tokens": 301}, policy)
    with pytest.raises(ValueError):
        inspect_current(item, stats | {"waves": 1}, policy)
