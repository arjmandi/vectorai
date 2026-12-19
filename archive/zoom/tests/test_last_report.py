from types import SimpleNamespace

import numpy as np
import pytest

from src.last import RULES
from src.last_report import evaluate, intervals, replay, verify_timers
from src.last_service import PLAIN, READERS, TARGETS, schedule


def test_replay():
    scores = {k: -np.arange(100, dtype=float) for k in PLAIN}
    t = {a: {(0.05, r): 1 for r in RULES} for a in TARGETS}
    expected = replay(scores, t)
    assert set(expected) == set(READERS)
    for ids, m, rounds in expected.values():
        assert ids == tuple(range(8))
        assert m >= 8 and 0 < rounds <= m
    with pytest.raises(ValueError):
        replay({}, t)


def test_paired():
    books = np.array([35, 37, 35, 37, 38])
    times = np.array([2.0, 2.0, 2.0, 2.0, 7.0])
    data = {a: dict(seconds=times, complete8=np.array([0, 1, 1, 1, 0])) for a in READERS}
    data["rate12_live"] = dict(seconds=times * 0.5, complete8=np.array([0, 1, 1, 1, 1]))
    rows = intervals(books, data, 200)
    assert len(rows) == 12 and rows[0]["works"] == 2
    assert rows[0]["estimate"] == 2.0 and rows[3]["estimate"] == 0.5
    assert rows[0]["lower"] == rows[0]["upper"] == 2.0


def test_panel():
    m = SimpleNamespace(
        n=2,
        lengths=np.arange(1, 11),
        rows=np.array([0, 1, 1]),
        evid=np.array([0, 1, 1, 2]),
        addr=np.array([0, 1, 5, 4]),
        needed=np.array([1, 2]),
    )
    ids = np.arange(2, 10)[None, :]
    x = evaluate(ids, m, np.array([1]), ids)
    assert x["complete8"][0] and x["any3"][0] and x["words"][0] == 52
    with pytest.raises(ValueError):
        evaluate(ids, m, np.array([2]), ids)


def test_order():
    n = 2
    x = np.zeros((2, n, len(READERS), 9))
    x[..., 0] = 1.0
    x[..., 2] = 1.0
    x[..., 5] = 8.0
    x[..., 6] = 1.0
    for t, i, j, arm in schedule(n, 5):
        x[t, i, READERS.index(arm), 8] = j
    verify_timers(x, schedule(n, 5))
    with pytest.raises(ValueError):
        verify_timers(x, schedule(n, 6))
    x[1, 0, 0, 5] = 12
    with pytest.raises(ValueError):
        verify_timers(x, schedule(n, 5))
