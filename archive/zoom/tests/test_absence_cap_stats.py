from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("torch")

from experiments.absence_budget import STATIC, aggregate
from experiments.absence_cap_stats import COMPARE, MARKS, effects, panel
from experiments.absence_service import parts
from experiments.absence_times import timings


@pytest.mark.parametrize("seed", range(6))
def test_lottery(seed, tmp_path):
    rng = np.random.default_rng(seed)
    groups = []
    rows = []
    for i in range(10):
        n = 200
        truth = rng.integers(0, 2, n)
        labels = {}
        for arm in STATIC:
            offered = rng.integers(0, 2, n)
            tp = truth * offered * rng.integers(0, 2, n)
            labels[arm] = np.column_stack([tp, (1 - truth) * (1 - offered), offered, truth])
        names = np.arange(n) % 20
        words = rng.integers(1, 100, n)
        methods = {k: rng.integers(1, 4, n) for k in MARKS}
        np.savez(tmp_path / f"absence_{i}_schedule_flow.npz", **methods)
        with (
            patch("experiments.absence_cap_stats.memory", return_value=(labels, names, words, {})),
            patch("experiments.absence_cap_stats.RESULTS", tmp_path),
        ):
            a, b = panel(i, "flow")
            groups.append(b)
            rows.extend(a)
    results = {r["method"]: r for r in aggregate(rows)}
    actual = {r["base"]: r for r in effects(groups, draws=25)}
    for k in (*COMPARE, "match"):
        assert actual[k]["value"] == pytest.approx(results["reserve_500"]["f1"])
        current = results["reserve_500"][k] if k in ("upper", "match") else results[k]["f1"]
        assert actual[k]["reference"] == pytest.approx(current)
    assert actual["work"]["value"] == pytest.approx(
        results["reserve_500"]["cost"] / results["many"]["cost"]
    )


@pytest.mark.parametrize("n", [1, 2, 10, 99, 100, 101, 513, 10000])
def test_time(n):
    k = list(parts(n))
    assert k[0][0] == 0 and k[-1][1] == n
    assert all(0 < b - a <= 512 for a, b in k)
    assert sum(b - a for a, b in k) == n
    policies = ["many", "mid_flow", "basis_flow", "cap_flow_reserve_500", "store_flow"]
    timing = {}
    keys = {}
    same = {}
    for run in (0, 1):
        for name, value, seconds in zip(
            policies, [0.75, 0.745, 0.72, 0.76, 0.65], [1.0, 0.80, 0.05, 0.4, 0.02], strict=True
        ):
            keys[run, name] = dict(f1=value, em=value)
            timing[run, name] = [
                dict(n=b - a, load_s=0.1 * seconds, serve_s=(b - a) * seconds) for a, b in k
            ]
            same[run, name] = int(name != "many")
    rows = timings(timing, keys, "many", policies, same, 100)
    for row in rows:
        assert row["cheapest"] == "mid_flow"
        assert row["identical"] == "many"
        if row["arm"] == "cap_flow_reserve_500":
            assert row["fast"] == pytest.approx(2)
            assert row["fast_lo"] == pytest.approx(2)
            assert row["strict_hi"] == pytest.approx(2.5)
