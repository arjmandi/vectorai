from itertools import combinations

import numpy as np
import pytest

from experiments.spectrum_cost import extrapolate, requirements, shared, source_cost
from experiments.spectrum_grade import ALL, FIELDS, PRIOR, expected
from src.spectrum_audit import DEPTHS, PRIMARY, RULES, depths, inspect
from src.spectrum_live import FIXED, MAIN, MENU, OLD, QUEUE, STATIC
from src.spectrum_reader import CUT, DEPTH, TARGET
from src.spectrum_stats import FIXED_PLANS, hindsight, report, whole_weights


def fixture(seed):
    rng = np.random.default_rng(seed)
    b = np.repeat(np.arange(24, 44), np.arange(5, 25))
    n = len(b)
    scores = rng.random((n, len(ALL), len(FIELDS)))
    ids = np.stack([rng.permutation(DEPTH) for _ in b])
    cheap = -np.sort(rng.normal(size=ids.shape))
    rich = cheap + rng.normal(size=ids.shape) * rng.random((n, 1))
    records = [inspect(i, x, y) for i, x, y in zip(ids, cheap, rich, strict=True)]
    last, stop, z = [np.stack(v) for v in zip(*records, strict=True)]
    tab = dict(book=b, ids=ids, cheap=cheap, rich=rich, last=last, stop=stop, z=z)
    seq = np.lexsort((ids, -rich))[:, :CUT]
    final = np.take_along_axis(ids, seq, axis=1)
    tab["static"] = np.repeat(final[:, None, :], len(STATIC), axis=1)
    scores[:, :, FIELDS.index("seconds")] = rng.uniform(0.01, 0.9, (len(b), len(ALL)))
    scores[:, :, FIELDS.index("depth")] = DEPTH
    scores[:, MENU.index(TARGET), FIELDS.index("exact")] = 1.0
    for j, k in enumerate(MENU):
        if k not in FIXED_PLANS:
            d = depths(stop[:, RULES.index(PRIMARY)], 0.0)
        elif k in FIXED:
            d = np.full(n, DEPTHS[FIXED.index(k)])
        else:
            continue
        scores[:, j, FIELDS.index("depth")] = d
        scores[:, j, FIELDS.index("exact")] = d >= last
        scores[:, j, FIELDS.index("seconds")] = 0.3 + 0.3 * d / DEPTH
    return tab, scores


@pytest.mark.parametrize("seed", range(3))
def test_lotteries(seed):
    tab, data = fixture(seed)
    result = report({"books": tab["book"]}, tab, data, ALL, FIELDS, PRIOR, n=21, repeats=5)
    assert len(result["mixtures"]) == 120
    assert len(result["limits"]) == 24
    assert all(r["minimum"] >= r["oracle"] - 1e-10 for r in result["limits"])
    assert [r["metric"] for r in result["repeats"]] == [
        "unique",
        "count",
        "risk",
        "mean_depth",
        "arrival_depth",
    ]
    family = sum(bool(r["family"]) for r in result["paired"])
    assert result["paired"][0]["family"] == family == 4 + 2 * len(FIXED_PLANS) - 1
    w = whole_weights(tab["book"])
    assert abs(w.sum() - 1.0) < 1e-12
    assert np.isclose(w[np.isin(tab["book"], [35, 37])].sum(), 1 / 19)
    mean = w @ data[:, :, FIELDS.index("exact")]
    full = np.array([mean[MENU.index(k)] for k in FIXED])
    row = next(
        r
        for r in result["mixtures"]
        if r["budget"] == "depth"
        and r["metric"] == "exact"
        and r["menu"] == "fixed"
        and r["name"] == MAIN
    )
    cap = row["limit"]
    best = max(full[np.array(DEPTHS) <= cap + 1e-10])
    for i, j in combinations(range(len(DEPTHS)), 2):
        price = (cap - DEPTHS[i]) / (DEPTHS[j] - DEPTHS[i])
        if 0 <= price <= 1:
            best = max(best, (1 - price) * full[i] + price * full[j])
    assert abs(best - row["best"]) < 1e-10
    assert np.isclose(mean[MENU.index(MAIN)] - best, row["gain"])
    for k in FIXED:
        res, d = expected(k, tab, None, None)
        assert np.all(d == DEPTHS[FIXED.index(k)])
        assert np.array_equal(d >= tab["last"], (res == tab["static"][:, 0]).all(1))


@pytest.mark.parametrize("budget", [0, 0.4, 0.7, 0.9, 1])
def test_last_bound(budget):
    n = 10
    a = np.array([8, 15, 12, 16, 8, 90, 98, 78, 10, 9])
    p = np.full(n, 1 / n)
    goal = round(n * budget)
    cost = (np.sort(a)[:goal].sum() + CUT * (n - goal)) / n
    assert np.isclose(hindsight(a, p, budget), cost)
    with pytest.raises(ValueError):
        hindsight(a, p, 1.3)


def test_inventory():
    data = dict(
        terms=1,
        plain=2,
        expanded=3,
        positions=4,
        sse=5,
        solve=6,
        plain_bytes=3,
        expanded_bytes=5,
        position_bytes=7,
        position_active=10,
        sse_bytes=11,
        field_bytes=13,
        text_bytes=1,
        old_base=8,
        old_pairs=9,
        old_bytes=128,
        old_pair_bytes=16,
    )
    assert source_cost("word", data) == (3, 3, 3, 1)
    assert source_cost("close", data) == (7, 10, 20, 1)
    assert source_cost("pairs", data) == (8, 12, 22, 1)
    assert source_cost("sse", data) == (13, 23, 33, 1)
    assert source_cost("scale", data) == (19, 25, 35, 1)
    assert source_cost(OLD[-1], data) == (17, 144, 154, 1)
    assert source_cost(OLD[0], data) == (8, 128, 128, 1)
    assert requirements("raw")[-1] == ["new_raw"]
    assert all(source_cost(k, data) == source_cost(TARGET, data) for k in QUEUE)
    hw = dict(
        load_shimmer=1,
        load_sse=3,
        new_sparse_load=2,
        new_scale_load=5,
        new_sparse_bytes=10,
        new_scale_bytes=15,
        new_sparse_active=7,
        new_scale_active=8,
    )
    stock = dict(shimmer=(100, 55), sse=(50, 25))
    assert shared(MAIN, hw, stock) == (11, 175, 95)
    assert shared(TARGET, hw, stock) == (9, 165, 88)
    assert shared("lexical", hw, stock) == (0, 0, 0)
    rows = [
        dict(
            name=k,
            n=3000,
            within_one=int(k in (TARGET, OLD[0])),
            writing=10,
            load=2,
            same_mix=0.1,
            work_weight=0.2,
        )
        for k in MENU
    ]
    prices = extrapolate(rows, 20)
    assert len(prices) == 3 * len(MENU)
    assert prices[0]["seconds"] == 312 and prices[-1]["seconds"] == 40012
    assert all(p["ratio"] == 1.0 for p in prices)
