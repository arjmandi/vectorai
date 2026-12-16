from collections import defaultdict

import numpy as np
import pytest

from experiments import lantern_test
from experiments.beacon_test import aggregate
from src.beacon_field import PRICES
from src.beacon_stats import transforms
from src.lantern_grade import (
    EXTRAS,
    PARTS,
    menu,
    summary,
    value_curve,
)
from src.lantern_grade import testing as queue
from src.lantern_stage import FAMILIES_ALL, Setting
from tests.test_lantern_stage import example


@pytest.mark.parametrize("seed", range(6))
def test_prices(seed):
    y, z, tables, est, ledger = example(seed + 98, 46)
    control = Setting("winner_fine", 8, 8, 37)
    v = list(value_curve(est, tables, control))
    assert len(v) == len(PRICES) * 5
    for row in v:
        assert row["gain"] >= -1e-12
        if row["states"] == 1:
            assert row["gain"] == 0 and row["gained"] == 0
        if row["price"] in (0, 64):
            assert row["gained"] == 0
        assert row["maximum"] + 1e-12 >= row["gain"]


def test_all(tmp_path, monkeypatch):
    y, z, tables, est, ledger = example(84, 42)
    rules = [
        (tag, Setting(k, step=37))
        for k in FAMILIES_ALL
        for tag in ("target", "half", "strict", "at050", "at090", "at100")
    ]
    jobs = menu(rules)
    assert len(set(queue())) == len(queue()) == 69
    assert len(jobs) == 185
    actions, calibration, receipts = lantern_test.observe("trial", y, est, tables, z, jobs)
    assert len(receipts) == 185
    assert {q["states"] for q in calibration} == {2, 3, 5, 15}
    sums = defaultdict(list)
    for row in calibration:
        sums[row["method"]].append(row)
    for items in sums.values():
        assert sum(v["actual"] for v in items) == items[0]["n"]
        assert np.isclose(sum(v["predicted"] for v in items), items[0]["n"])
    # Use a fresh draw with the exact same seed to obtain the known marks.
    from tests.test_beacon_field import sample

    _, _, grades, source, article = sample(84, 42)
    d = dict(scores=grades, source=source, article=article)
    profiles, counts, diagnosis = lantern_test.grade("trial", est, tables, y, z, d, jobs, actions)
    assert len(diagnosis) == len(PARTS)
    canonical = list(value_curve(est, tables, dict(jobs)["fixed_15"]))
    for v in diagnosis:
        s = next(row for row in canonical if row["step"] == 37 and row["states"] == v["states"])
        assert abs(s["mean"] - v["predicted"]) < 1e-11
        assert np.isclose(v["predicted"], v["expected_weighted"] - v["expected_reads"] * 0.125)
    for name in actions:
        stats = transforms(profiles[name], np.ones((1, len(profiles[name]))), EXTRAS)
        action = actions[name][0]
        np.testing.assert_allclose(stats["first"], action.first.mean())
        np.testing.assert_allclose(stats["second"], action.more.mean())
        np.testing.assert_allclose(
            stats["rounds"], (action.first > 0).mean() + (action.more > 0).mean()
        )
        assert np.isclose(
            stats["first_tokens"][0] + stats["second_tokens"][0],
            ledger.choose(action.mask)["tokens"].mean(),
        )
    monkeypatch.setattr(lantern_test, "RESULTS", tmp_path)
    data = lantern_test.record(profiles)
    results = summary(aggregate(data, counts, ["trial"]), data)
    assert len(results) == 370
    for row in results:
        assert np.isclose(row["first"] + row["second"], row["reads"])
