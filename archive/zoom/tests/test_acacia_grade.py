from types import SimpleNamespace

import numpy as np
import pytest

from src.acacia import inventory
from src.acacia_decision import forecast_names, names, place, predictions
from src.acacia_flow import Q
from src.acacia_grade import grade, inspect, pack, score, stable


def test_margin_needs_strict_lead_and_python_int():
    a = np.array([[-1, 0, 4, 12], [5, 1, 4, 13], [7, 7, 7, 7]], "i8")
    b = np.array([8, 8, 1 << 60], "i8")
    assert stable(a, b).tolist() == [
        [True, False, False, False],
        [True, False, False, True],
        [False, False, False, False],
    ]


def test_true_improvement_must_cover_claim():
    p = np.full((3600, 2), Q, "i")
    p[:, 1] = 0
    base = np.array([0, 0])
    n = 3600 * Q**2
    hit = np.zeros(3600, bool)
    assert score(p, hit, base, np.array([0, n])).tolist() == [n, 0]
    with pytest.raises(ValueError):
        score(p, hit, base, np.array([0, n + 1]))


def test_missing_extension_can_limit_reachable_quotes():
    views = (((0, 1),), ((0, 2),), ((5, 60),), ((5, 149),))
    shape = np.zeros((4, 6), "i")
    shape[:, 0] = [1, 2, 55, 144]
    a = inventory([["x"], ["xy"], ["z"], ["za"]])
    r = SimpleNamespace(views=views, shape=shape, outcome=a)
    p = np.repeat(np.array([1, 0, 3, 5], "i")[:, None], 12, 1) * (Q // 8)
    v = place(r, predictions(a, p, 11))
    g = grade(r, v, np.array([False, False, True, True]), 11)
    assert g["available"].tolist() == [False, True, True]
    assert not g["possible"].any() and g["lost"][0].tolist() == [1, 0]
    assert not g["lost"][2::3].any()
    d = dict(
        pick=11,
        books=np.arange(16),
        labels=np.array(forecast_names(11)),
        methods=np.array(names(11)),
        **pack([pack([g] * 30)] * 16),
    )
    assert inspect(d, "val") is d
    d["lost"][1, 2, 2, 1] = 1
    with pytest.raises(ValueError):
        inspect(d, "val")
