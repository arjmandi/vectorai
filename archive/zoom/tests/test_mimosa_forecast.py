import numpy as np
import pytest

from src.mimosa_compare import METRICS, choose, paired, settings, summary
from src.mimosa_features import Record
from src.mimosa_fit import initialize
from src.mimosa_forecast import (
    ALL,
    MAIN,
    TOP,
    check_posterior,
    feature_digest,
    marks,
    measure,
    predict,
    receipt,
)


def record():
    ptr = np.arange(26) * 8
    rng = np.random.default_rng(42)
    return Record(
        1,
        ptr,
        np.arange(25) * 300,
        rng.normal(size=(200, 8)).astype("f"),
        rng.normal(size=(25, 4)).astype("f"),
    ).check()


def test_legal_traces_sealed_before_grading():
    y = record()
    t, stats = marks(y, [[(0, 1, 0), (300, 302, 1)], [], [(50, 55, 100)], [], []])
    assert stats == dict(missing=3, outside=1, long=0, multiple=1, present=1)
    assert t.tolist() == [[0, 0, 1], [1, 8, 10]]
    w = initialize((8, 4))
    stamp = feature_digest(y)
    assert len(ALL) == 54
    for option in ALL:
        logits = predict(y, w, option)
        a, _ = receipt(y, option, logits, stamp)
        b, r = receipt(y, option, logits, stamp, t)
        assert a == b
        grade = measure(t, stats, r)
        assert grade["hit1024"] == 1 and grade["empty"] == 5
        assert grade["interval"] == 0 and grade["right_empty"] == 4
        np.testing.assert_allclose(a["empty_probability"] + a["retained1024"], 5)
        assert grade["logloss"] > 0
    s, m, top = r
    top[0, 0, 1] = 1000
    with pytest.raises(ValueError):
        check_posterior(y, s, m, top)


def test_too_long_is_empty_and_never_earns_hits():
    m = record()
    m.ptr[-1] += 295
    m.x = np.zeros((m.ptr[-1], 8), "f")
    t, stats = marks(m, [[], [], [], [], [(7200, 7425, 0)]])
    assert not len(t) and stats["long"] == 1 and stats["present"] == 0
    option = ALL[0]
    w = initialize((8, 4))
    a, r = receipt(m, option, predict(m, w, option), feature_digest(m), t)
    assert a["intervals"] > 1024
    z = measure(t, stats, r)
    assert all(z["hit" + str(k)] == 0 for k in TOP)
    assert not z["interval"] and not z["forced_doc"] and z["right_empty"] == z["empty"]


def test_order_selection_and_bootstrap():
    rows = []
    for i in [3, 67, 29]:
        for o in ALL:
            scores = {m: 15 for m in METRICS}
            scores["logloss"] = 30 + abs(o.epoch - 7)
            rows.append(
                dict(
                    book=i,
                    option=o.name,
                    questions=30,
                    intervals=400,
                    largest=260,
                    words=100,
                    empty_probability=9,
                    mass_error=1e-14,
                    missing=4,
                    outside=3,
                    long=1,
                    multiple=0,
                    present=22,
                    empty=9,
                    right_empty=8,
                    **{"retained" + str(k): 8 for k in TOP},
                    **scores,
                )
            )
    sums, totals = summary(rows, ALL, [3, 67, 29])
    assert totals.shape == (54, 3, len(METRICS))
    with pytest.raises(ValueError):
        summary(rows[::-1], ALL, [3, 67, 29])
    menu = settings(choose(sums))
    assert len(menu) == 16 and all(s.epoch == 7 for s in menu)
    assert all(not s.adjustment for s in menu if s.mode == "independent")
    data = totals[[ALL.index(s) for s in menu]].copy()
    i = [s.meeting for s in menu].index(MAIN)
    data[i, :, 0] -= 3
    data[i, :, 1] += 6
    data[0, :, 1] += [12, -6, -6]
    data[1, :, 1] += [-6, 12, -6]
    report = paired(data, menu, draws=500)
    (score,) = [r for r in report if r["metric"] == "logloss" and r["against"] == "all_controls"]
    assert score["positive"] == 500 and abs(score["gain"] - 0.1) < 1e-12
    (z,) = [r for r in report if r["metric"] == "interval" and r["against"] == "all_controls"]
    assert abs(z["gain"] - 20) < 1e-12 and z["lo"] < 0
