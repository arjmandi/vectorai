from itertools import product

import numpy as np
import pytest

from experiments import fable_report
from experiments.fable_grade import cohorts, compress, values
from experiments.fable_report import analyze, table
from src.fable import LIMITS
from src.fable_model import BUDGETS
from src.fable_view import methods


def test_reveals_and_ceiling():
    words = np.array([120, 170, 260, 125, 55])
    marks = np.array([1, 5, 7, 9], dtype="u8")
    shown = np.array([[1, 1, 1], [1, 5, 5], [2, 3, 7], [1, 9, 13]], dtype="u8")
    data = values(shown, words, LIMITS, marks, True)
    assert np.array_equal(
        data["complete"].astype(int), [[1, 1, 1], [0, 1, 1], [0, 0, 1], [0, 1, 1]]
    )
    assert np.array_equal(data["ceiling"], data["complete"])
    assert np.allclose(data["fraction"][-2], [1 / 3, 2 / 3, 1])
    assert np.all(data["hit"])
    groups = {"all": np.ones(4, bool), "small": np.array([1, 0, 1, 0], bool)}
    rows = list(compress(data, groups))
    assert len(rows) == 6 and rows[0]["complete"] == 1 and rows[-1]["complete"] == 2
    with pytest.raises(ValueError):
        values(shown, words, LIMITS, np.array([0, 5, 7, 9], "u8"), True)


def test_cohorts():
    grade = dict(
        origin="north",
        questions=[
            dict(evidence=[0], explicit="implicit", kind="prediction"),
            dict(evidence=[0, 1], explicit="explicit", kind="setting"),
        ],
    )
    data = cohorts(grade, ["Who?", "When?"], set())
    assert data["implicit"].tolist() == [True, False]
    assert data["multiple"].tolist() == [False, True]
    assert data["origin_north"].sum() == 2 and data["distinct"].sum() == 2


def test_group_replay():
    select = {"all": np.array([True, True])}
    inputs = np.array([[1, 1, 1], [2, 2, 2]], dtype="u8")
    data = values(inputs, np.array([50, 55]), LIMITS, np.array([1, 3], dtype="u8"), True)
    rows = [dict(story="a", method="first", **x) for x in compress(data, select)]
    v, n = table(rows, ["first"], ["a"])
    assert v.shape == (1, 1, 4, 8) and n[0] == 2 and v[0, 0, 0, 0] == 0.5
    with pytest.raises(ValueError):
        table(rows[:-1], ["first"], ["a"])


def test_pipeline(monkeypatch):
    tests = ("val", "test")
    monkeypatch.setattr(fable_report, "catalog", lambda split: [{"story": "a"}, {"story": "b"}])
    monkeypatch.setattr(fable_report, "COUNTS", {t: (2, 4) for t in tests})
    monkeypatch.setattr(fable_report, "work", lambda *a: ({"share": 0.2}, []))
    choices = None
    for sp in tests:
        rows = []
        for budget in BUDGETS:
            menu = methods(budget, choices[budget] if choices else None)
            for s, k, mode in product(("a", "b"), menu, fable_report.modes(sp)):
                masks = np.array([[1, 1, 1], [1, 3, 3]], "u8")
                if k == "first" or k == "path50_100":
                    masks[1, 0] = 2
                val = values(masks, np.array([70, 75]), LIMITS, np.array([1, 2], "u8"), True)
                g = {"all": np.array([True, True]), "single": np.array([True, True])}
                rows.extend(
                    dict(story=s, split=sp, budget=budget, mode=mode, method=k, **r)
                    for r in compress(val, g)
                )
        choices, d = analyze(sp, rows, choices)
        assert all(t == dict(direct="first", path="path50_100") for t in choices.values())
        assert not any(t["positive"] for t in d["goals"] if t["primary"])
