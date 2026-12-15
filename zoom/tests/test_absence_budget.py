from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("torch")

from experiments.absence_budget import PRIMARY, STATIC, aggregate, interval, review


@pytest.mark.parametrize("seed", range(6))
def test_lottery(seed):
    rng = np.random.default_rng(seed)
    dataset = []
    groups = []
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
        methods = {k: rng.integers(1, 4, n) for k in PRIMARY}
        with patch(
            "experiments.absence_budget.memory", return_value=(labels, names, words, methods)
        ):
            q, r = review(i, "flow")
            dataset.extend(q)
            groups.append(r)
    result = {r["method"]: r for r in aggregate(dataset)}
    diff = {r["base"]: r for r in interval(groups, draws=28)}
    for k in ("upper", "same", "match", "many", *PRIMARY[1:]):
        assert diff[k]["value"] == pytest.approx(result["option_500"]["f1"])
        current = result["option_500"][k] if k in ("upper", "same", "match") else result[k]["f1"]
        assert diff[k]["control"] == pytest.approx(current)
    assert diff["cost"]["value"] == pytest.approx(result["option_500"]["frac"])
    assert diff["work"]["value"] == pytest.approx(
        result["option_500"]["cost"] / result["many"]["cost"]
    )
