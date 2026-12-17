from dataclasses import replace

import numpy as np
import pytest

from experiments import guten_report as report
from src.guten_display import DIRECT, FINAL, FORECASTS, RATES
from src.guten_windows import QUANTUM


def sample():
    dimensions = (4, 5, len(FINAL), 3)
    mask = np.zeros(dimensions, dtype=bool)
    gain = np.zeros(dimensions, "i8")
    x = np.zeros(dimensions, "i4")
    size = np.ones(dimensions[:2], "i4")
    return report.Evidence(
        FINAL, x, gain, mask, mask.copy(), size, size, np.ones((*size.shape, 3), bool)
    )


def test_ties_and_disjoint_groups():
    a = sample()
    assert report.selection(a.methods, a.hits) == dict(plan=FORECASTS[0], direct=DIRECT[0])
    for name in (DIRECT[-1], RATES[-1], FORECASTS[11], "independent_blend_clause", "grid4"):
        a.hits[:, :, FINAL.index(name)] = True
    assert report.selection(a.methods, a.hits) == dict(plan=FORECASTS[11], direct=DIRECT[-1])


def test_pair_uses_every_book_once_per_draw(monkeypatch):
    a = sample()
    a.hits[:2, :, FINAL.index(FORECASTS[0]), 1:] = True
    a.hits[1:, :, FINAL.index(DIRECT[0]), 2] = True
    pair = report.selection(a.methods, a.hits)
    monkeypatch.setattr(report, "draw", lambda n: n * np.eye(n, dtype=int))
    d = {r["against"]: r for r in report.contrast(a, pair)}[DIRECT[0]]
    assert d["delta48"] == 0 and d["delta112"] == 0.5 and d["delta224"] == -0.25
    assert d["deltamean"] == pytest.approx(1 / 12)
    assert d["lomean"] == pytest.approx(-1 / 3)
    assert d["himean"] == pytest.approx(np.quantile(np.array([2, 1, -1, -1]), 0.975) / 3)


def test_decision_is_conjunctive(monkeypatch):
    monkeypatch.setattr(report, "REPS", 120)
    e = sample()
    e.hits[:, :, 0] = True
    e.hits[:, 1:, FINAL.index(DIRECT[0])] = True
    pair = report.selection(e.methods, e.hits)

    def accept(a):
        return report.criteria(a, pair, report.outcomes(a, pair), list(report.contrast(a, pair)))[0]

    assert accept(e)["passed"] == 1
    x = e.x.copy()
    x[0, 0, 0, 1] = 100
    assert accept(replace(e, x=x))["passed"] == 0
    e.hits[:, 0, FINAL.index(DIRECT[0]), 2] = True
    assert accept(e)["positive"] == 1 and accept(e)["wins"] == 0 and accept(e)["passed"] == 0


def test_only_common_utilities_can_be_compared():
    a = sample()
    pair = report.selection(a.methods, a.hits)
    a.gain[:, :, 0] = QUANTUM
    v = {x["against"]: x for x in report.changes(a, pair)}
    for k in [DIRECT[0], "grid4", "grid16", "grow_blend_clause"]:
        assert v[k]["same_measure"] == 1 and v[k]["numerical_gain"] == 1.0
    for k in [FORECASTS[1], DIRECT[1], RATES[0], DIRECT[-1]]:
        assert v[k]["same_measure"] == 0 and v[k]["numerical_better"] == -1
    rows = list(report.levels(a, pair))
    assert len(rows) == 7 and [r["same_measure"] for r in rows] == [1] * 3 + [0] * 4
    a.gain[:, :, FINAL.index("grid16")] = 1
    with pytest.raises((AssertionError, ValueError)):
        list(report.levels(a, pair))


def test_independent_lost_words():
    a = sample()
    j = FINAL.index("independent_blend_clause")
    a.x[1, 2, j] = [99, 30, 270]
    a.hits[1, 2, j] = [True, False, True]
    row = report.outcomes(a, report.selection(a.methods, a.hits))[j]
    assert row["hits"] == 2 and row["lost12"] == 5 and row["lost23"] == 112
    assert row["lost_cases"] == 1 and not row["nested"]
