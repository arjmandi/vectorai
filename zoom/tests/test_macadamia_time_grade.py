import numpy as np

from src.macadamia_time_grade import (
    COSTS,
    EIGHT,
    FIXED,
    FOCUS,
    NAMES,
    P,
    comparison,
    eligible,
    fastest,
    rivals,
    summarize,
)


def test_late_memberships_and_f1_preserved():
    n = 48
    raw = np.zeros((P, 2, n, 6))
    late = np.arange(n) < 3
    hard = np.arange(n) == 20
    raw[:, :, :, 0] = 0.8
    raw[:, :, :, 1] = 1
    raw[:, :, :, 2] = 0.8 * late
    raw[:, :, :, 3] = 0.8 * hard
    raw[:, :, :, 5] = 0.8
    count, detail = summarize(raw, np.arange(n), late, hard)
    assert count.sum(0).tolist() == [48, 48, 3, 1]
    assert np.isclose(detail[:, 0, 0, 2].sum(), 2.4)
    assert np.isclose(detail[:, 0, 0, 3].sum(), 0.8)


def test_full_subject_and_exclusion_among_ties():
    costs = np.ones(P)
    costs[FOCUS] = 0.25
    mask = rivals()["all"]
    assert fastest(costs, np.ones(P, bool), mask) == 0
    assert fastest(costs, ~mask, mask) is None
    assert FIXED.sum() == 20 and FIXED[EIGHT] and not FIXED[FOCUS]


def test_numerical_floor_and_failed_repeat():
    x = np.full((3, P, 2, 6), 0.95)
    ref = np.full((3, 2, 4), 0.96)
    ref[2, 0, 2] = np.nan
    x[0, FOCUS, 1, 1] = 0.949999
    ok = eligible(x, ref, 0.01)
    assert ok[0, FOCUS].tolist() == [True, False]
    assert ok[1, FOCUS].all() and not ok[2, FOCUS, 0]


def test_best_qualifying_rival_changes_with_the_trial():
    n = 4
    a = dict(reference=np.ones((n, 4)) * 0.90, valid=np.ones(n, bool))
    cost = np.full((P, 2, len(COSTS)), 3.0)
    cost[FOCUS, :, :2] = 1.0
    cost[0, :, :2] = 1.7
    cost[1, :, :2] = 2.5
    x = np.ones((n, P, 2, 6)) * 0.90
    x[:, 0, 1, 1] = 0.88
    x[:, FOCUS, 1, 2] = 0.897
    _, rows = comparison(x, a, cost)
    q = [
        r for r in rows if r["reference"] == "both" and r["clock"] == "outer" and r["pool"] == "all"
    ]
    strict, second, mean, first, other, w = q
    assert strict["winner"] == NAMES[0] and first["winner"] == NAMES[0]
    assert mean["winner"] == w["winner"] == NAMES[1]
    assert mean["twice"] == second["twice"] == 0 and other["twice"] == w["twice"] == 1
    assert mean["speed"] == w["speed"] == 2.5 and w["reciprocal"] == 0.4
