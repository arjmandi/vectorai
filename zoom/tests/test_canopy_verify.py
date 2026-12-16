from collections import defaultdict

import numpy as np
import pytest

from experiments.canopy_test import choices, collect, enhanced
from src.beacon_field import BITS
from src.beacon_panel import build
from src.beacon_stats import transforms
from src.canopy_fit import before
from src.canopy_verify import (
    diagnostics,
    distribution,
    intervals,
    observed_risks,
    predictive,
    strata,
    utilities,
)
from tests.test_beacon_field import sample
from tests.test_canopy_use import example


@pytest.mark.parametrize("seed", range(14))
def test_rival_counts(seed):
    y, z, s, a, _ = sample(seed, 64)
    cases = observed_risks(y, z, s, a)
    i, j = np.nonzero(a)
    k = before(y, z)[i, j]
    for r, v in enumerate(cases):
        assert v[0] == j[r]
        t = [h for h in range(8) if h != j[r]]
        assert np.array_equal(k[r, t], BITS[int(v[2]), :7])
        assert v[3] == s[i[r], j[r], 1]
    obs = list(strata(cases))
    assert len(obs) == 6
    for cnt in range(2):
        good, bad, all_ = [item[2].sum(0) for item in obs[cnt * 3 : cnt * 3 + 3]]
        np.testing.assert_allclose(good + bad, all_)
        assert np.isclose(good.sum(), cases[:, 3].sum())
        assert all_.sum() == len(i)
    for _, _, c in obs:
        w, truth, p, b = distribution(c)
        assert np.allclose(truth[:, 0], 1)
        assert np.allclose(truth[:, 127], c[:, 0] / w)
        assert np.allclose(b, 1 - truth[:, 127])
        assert np.all(1 - truth[:, 8] <= p[:, 3] + 1e-12)


def test_diagnostics_boundaries():
    # Build true populations where rival sets are categorical or independent.
    rows = []
    for mask in range(128):
        rows.append([0, 2, mask, 0.5])
    for mask in [1, 2, 4, 8, 16, 32, 64]:
        rows.append([2, 4, mask, 0.4])
    rows.extend([[3, 5, 0, 1.0], [4, 2, 7, 0.2]])
    records = list(diagnostics(np.array(rows, float)))
    h = [z for z in records if z["rule"] == "entropy" and z["depth"] == 48]
    assert len(h) == 6 * 9
    for v in h:
        assert v["maximum"] < 1e-12
        if v["rivals"] == "interior":
            assert v["subsets"] == 119
    assert max(q["mae"] for q in records if q["rule"] == "independent") > 0.0001
    with pytest.raises(ValueError):
        list(strata(np.array([[0, 0, 128, 0.4]])))


@pytest.mark.parametrize("seed", range(7))
def test_prediction(seed):
    y, z, s, a, _ = sample(seed + 9, 140)
    f = example(108 + seed, len(a))
    stats = list(predictive(y, z, s, a, f))
    assert len(stats) == 45
    for level in ("positive", "residual", "pooled"):
        keep = [
            x
            for x in stats
            if x["category"] == level and x["rivals"] == "one" and x["rule"] != "none"
        ]
        assert np.ptp([r["mean"] for r in keep]) < 1e-12
        assert np.ptp([r["brier"] for r in keep]) < 1e-12
    assert all(0 <= v["brier"] <= 1 and 0 <= v["movement"] <= 1 for v in stats)
    assert len(list(utilities(y, s, a, f))) == 3


def test_replay():
    assert len(set(choices())) == len(choices()) == 42
    entries = defaultdict(list)
    counts = {}
    for h in range(3):
        data = sample(h + 22, 120)
        ledger = build(*data)
        acts = [("all", np.full(120, 255, np.uint8)), ("empty", np.zeros(120, np.uint8))]
        collect(h, ledger, acts, entries, counts)
        score = transforms(entries["empty"][-60:], np.ones((1, 60)), ("grounded",))
        assert np.isclose(score["grounded"][0], (ledger.source[:, 0] * ledger.f1[:, 0]).mean())
    rows = enhanced(entries, counts, range(3))
    assert len(rows) == 8
    for v in rows:
        assert v["f1"] >= v["grounded"] - 1e-12
    i = list(intervals(entries, ["all", "empty"], 200))
    assert len(i) == 6 and i[1]["estimate"] == i[2]["estimate"] == 0
