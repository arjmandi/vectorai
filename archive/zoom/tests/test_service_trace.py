import numpy as np
import pytest

from src.lineage import PANELS, POLICIES
from src.service_trace import all_individual, cases, compare_time


def test_repetition_bound_is_sharp():
    for a, b, c, d in ((1, 1, 1, 2), (3, 2, 2, 1.9), (5, 0.1, 3, 7)):
        out = compare_time([a, b, b, b, 0, b, 0, 0], [c, d, d, d, 0, d, 0, 0])
        for r in (0, 1e-4, 0.03, 1, 100, 1e9):
            assert (c + r * d) / (a + r * b) <= out["repeat_ceiling"] + 1.0e-10
            if r >= 1:
                assert (c + r * d) / (a + r * b) <= out["after_one_block_ceiling"] + 1.0e-10
        assert out["free_initial"] >= out["observed"]
        assert out["favorable"] == out["observed"]
    with pytest.raises(ValueError):
        compare_time([0] * 8, [1] * 8)


def test_same_sample_different_competitor_set():
    q = np.ones((2501, len(POLICIES), 4))
    q[:, 0, 0] = 0.995
    q[:, POLICIES.index("earlier"), 3] = 0.92
    prices = np.ones((len(POLICIES), 8))
    prices[:, 1] = [1, 2, 3, 0.9, 2, 1.5, 2.5, 8]
    table = {}
    trials = list(cases("part1", q, q > 0, prices, table, 10000))

    def pick(label, dims, tol):
        return next(
            r
            for r in trials
            if r["pool"] == label and r["measures"] == dims and r["tolerance"] == tol
        )

    assert pick("all", 2, 0.01)["alternative"] == "selective"
    assert pick("direct", 2, 0.01)["speed_if_qualified"] == 1.75
    assert pick("direct", 4, 0.01)["alternative"] == "eight"
    assert pick("direct", 4, 0.0)["speed_if_qualified"] == ""
    assert pick("direct", 2, 0.0)["joint"] == 0


def test_all_panels_must_succeed_together():
    ok = np.ones(4, bool)
    states = [[1, 0, 1, 1], [0, 1, 1, 1], [1, 1, 1, 0]]
    records = {
        ((2, 0.01, "direct"), k): (ok, np.array(v, bool))
        for k, v in zip(PANELS, states, strict=True)
    }
    row = next(all_individual(records))
    assert row["observed"] == 0 and row["joint"] == 1 and row["defined"] == 3
