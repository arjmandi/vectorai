import numpy as np

from experiments import guten_live_report as r


def test_dynamic_excluded_and_floor_inclusive():
    n = len(r.READERS)
    f = r.READERS.index(r.ALL)
    grade = np.full((2, n), 0.75)
    time = np.full((2, n), 3.0)
    grade[0, f] = 0.76
    grade[1, f] = 0.760001
    time[:, 0] = 1.0
    time[:, 3] = 2.0
    active, eligible = r.fastest(grade, time)
    assert active.tolist() == [3, f]
    assert eligible[0].all() and eligible[1].sum() == 1


def test_comparison_ready_and_full(monkeypatch):
    monkeypatch.setattr(r, "REPS", 50)
    n = len(r.READERS)
    q = 4
    x = np.zeros((4, n, q, 3), "i4")
    y = x.astype(bool)
    y[:, :, 1:, :] = True
    t = np.ones((4, n)) * 6.0
    t[:, 0] = 1.0
    t[:, 1] = 2.0
    t[:, 5] = 3.0
    a = r.Data(y, x, t, np.full(4, 17.0), np.ones(4), {k: t / 10 for k in r.PAID + r.COLUMNS})
    stats, checks, goals, comparisons, details = r.report(a)
    assert len(details) == n * len(r.COLUMNS) and len(comparisons) == 2 * n
    assert (stats[0]["relative"], stats[0]["open_ratio"]) == (6.0, 3.5)
    assert stats[0]["cold_ratio"] == 24 / 19
    assert checks[2]["ratio"] == 3 and checks[2]["ready"] == 2
    assert goals[0]["passed"] and goals[0]["strong"]
    assert not goals[1]["passed"]
    assert all(v["average"] == 0 and v["changed"] == 0 for v in comparisons)
