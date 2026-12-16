from collections import defaultdict

import numpy as np
import pytest
from scipy.optimize import linprog

from experiments.beacon_test import aggregate, instruments
from src.beacon import outcomes
from src.beacon_bound import search, verify
from src.beacon_field import PREFIX, SIZE
from src.beacon_panel import build, summary
from src.beacon_search import STATIC
from src.beacon_stats import (
    METRICS,
    benchmark,
    draws,
    envelope,
    interval,
    probability_check,
    totals,
    transforms,
)
from tests.test_beacon_field import model, sample


@pytest.mark.parametrize("seed", range(16))
def test_best(seed):
    r = np.random.default_rng(seed)
    scores = r.random((9, 9))
    budget = r.random(9) * 8
    budget[0] = 0
    budget[-1] = 8
    best, left, right, frac = envelope(scores, budget)
    for i, y in enumerate(scores):
        out = linprog(-y, A_ub=[np.arange(9)], b_ub=[budget[i]], A_eq=[np.ones(9)], b_eq=[1])
        assert out.success and best[i] == pytest.approx(-out.fun)
        assert left[i] <= right[i]
        assert (1 - frac[i]) * left[i] + frac[i] * right[i] <= budget[i] + 1e-10
        assert np.isclose(best[i], (1 - frac[i]) * y[left[i]] + frac[i] * y[right[i]])


def test_pooled():
    values = sample(22, n=180)
    ledger = build(*values)
    for k in range(9):
        x = ledger.choose(np.full(ledger.n, (1 << k) - 1))
        expected = summary(x, ledger.flags)
        rows = totals(ledger, x)
        got = transforms(rows, np.ones((1, len(rows))))
        for key in METRICS:
            assert np.isclose(expected[key], got[key][0])
    x = draws([5, 12, 3], 25)
    assert x.shape == (26, 20)
    assert np.all(x[:, :5].sum(1) == 5) and np.all(x[:, 5:-3].sum(1) == 12)
    z = interval(np.array([1.0, 0.0, 3.0]))
    assert z["lo99"] < z["lo"] < 1 < z["hi"] < z["hi99"]


@pytest.mark.parametrize("seed", range(4))
def test_price_and_draws(seed):
    entries = defaultdict(list)
    counts = {}
    fixed = defaultdict(lambda: [0] * 5)
    denominators = [0] * 4
    panels = ("first", "second")
    for j, key in enumerate(panels):
        args = sample(seed * 4 + j, n=128)
        ledger = build(*args)
        y, raw, _, source, _ = args
        live = outcomes(*args)
        h = model(y)
        r = np.random.default_rng(seed)
        choices = [
            ("first", r.integers(256, size=ledger.n), False, False),
            ("second", r.choice(PREFIX, size=ledger.n), True, False),
        ]
        for label in STATIC:
            for k in range(9):
                mask = r.choice(np.flatnonzero(SIZE == k), size=ledger.n)
                choices.append((label + "_" + str(k), mask, False, True))
        for name, rows, hist, bound in instruments(key, ledger, choices, live):
            entries[name].extend(rows)
            counts[name, key] = hist
            if bound:
                fixed[name] = [a + b for a, b in zip(fixed[name], bound, strict=True)]
        denominators = [a + int(b) for a, b in zip(denominators, ledger.flags.sum(0), strict=True)]
        cal = probability_check(y, raw, h, source)
        assert len(cal) == 6 and all(0 <= c["brier"] <= 2 for c in cal)
    result = aggregate(entries, counts, panels)
    assert len(result) == 3 * (27 + 3)
    proof = search(denominators, list(fixed), list(fixed.values()))
    exact, choices = verify(proof)
    assert 0 <= exact["reads"] <= 8 and np.isclose(sum(v["share"] for v in choices), 1)
    with pytest.raises(ValueError):
        verify(dict(proof, unit=1))
    with pytest.raises(ValueError):
        verify(dict(proof, denom=[0, 0, 0, 0]))
    table, front, contrasts, check = benchmark(entries, ["first", "second"], replicates=150)
    assert len(table) == 2 * len(contrasts) == 2 * len(METRICS)
    assert len(front) == len(check) == 2
    assert all(
        0 <= r["alternative"] <= 1 and r["pass_all"] <= r["pass_mean"]
        for r in [
            dict(x, **{k: y[k] for k in ("pass_all", "pass_mean")})
            for x, y in zip(front, check, strict=True)
        ]
    )
    entries["first"][0]["n"] -= 1
    with pytest.raises(ValueError):
        benchmark(entries, ["first", "second"], replicates=5)
