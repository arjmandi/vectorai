from types import SimpleNamespace

import numpy as np
import pytest

from src.cashew_grade import Panel, select, value, words
from src.mango_stats import DRAWS
from src.pansy import PRODUCT


def test_replay_can_never_spend_a_later_observation_early():
    n = 2
    z = dict(
        p=np.tile(np.r_[0.9, np.full(7, 0.01)], (n, 1)),
        rank=np.tile(np.arange(8), (n, 1)),
        choices=np.zeros((n, 10, 8)),
        nonempty=np.ones(n, bool),
        leader=np.zeros(n, int),
        ids=np.tile(np.arange(8), (n, 1)),
        endpoints=np.array([[0, 5], [0, 5]]),
    )
    z["choices"][:, PRODUCT, 5:7] = 0.6
    e = dict(
        depth=np.ones(n, int),
        order=np.tile(np.r_[0, np.full(7, -1)], (n, 1)),
        score=np.ones((n, 8)),
        peak=np.full((n, 8), 0.9),
        credit=np.zeros((n, 8)),
        posterior=np.full((n, 8), 0.95),
        nonempty=np.ones((n, 8), bool),
        raw=np.zeros((n, 8, 7)),
    )
    e["credit"][:, 0] = 1.0
    e["raw"][:, 0, :2] = [6, 10]
    c, x = select(z, e, np.array([0, 1]))
    assert c.tolist() == [8, 0]
    doc = [" blue gold"]
    items = words(x, doc)
    assert items.tolist() == [[0, 1, 5], [0, 6, 10]]
    job = SimpleNamespace(docs=doc, refs=[["blue"], ["blue"]], labels=np.array([0, 1]))
    result = value(
        items,
        job,
        np.arange(2),
        dict(late=np.ones(2, bool), hard=np.zeros(2, bool)),
        lambda s, r: (s in r, float(s in r)),
    )
    assert result.tolist() == [[1, 1, 1, 0, 1, 1], [0, 0, 0, 0, 0, 0]]
    with pytest.raises(ValueError):
        select(z, e, np.array([0, 2]))


def test_different_work_is_exposed_and_cheaper_mixture_is_binding():
    m = DRAWS + 1
    n = np.tile(np.array([2048, 2048, 77, 27]), (m, 1))
    frontier = np.broadcast_to(np.linspace(0.5, 0.82, 9), (m, 9))
    ref = np.full((m, 4), 0.84)
    cost = np.tile([1.7, 1.49], (m, 1))
    p = Panel(n, frontier, ref, cost, np.ones(m, bool))
    ans = np.column_stack([n * 0.84, n[:, :2] * 0.75])
    fee = np.full(m, 1535)
    b = fee.copy()
    b[1] -= 1
    change = np.zeros(m)
    row, pairs, joint = p.summary(1535, (ans, fee, change), (ans, b, change))
    assert row["different_bills"] == 1
    assert {q["against"] for q in pairs} == {
        "fixed",
        "exact_mixture",
        "mixture",
        "eight",
        "shuffle_actual_cost",
    }
    assert joint[0]["joint"] == DRAWS and joint[1]["joint"] == 0 and joint[1]["quality"] == DRAWS
