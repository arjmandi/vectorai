from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

from experiments.cube_compare import collect, prediction_error
from src.cube_compare import pooled, summarize
from src.cube_decision import CAPS, MORE, effective, fixed, scenarios, threshold
from src.cube_exact import one
from src.cube_features import Screen
from src.cube_models import FIRST, MODELS, recover, targets
from src.cube_table import Table


def synthetic(n=8, seed=7):
    rng = np.random.default_rng(seed)
    price = np.array(
        [
            [32 + sum(x for i, x in enumerate(q) if s >> i & 1) for s in range(16)]
            for q in rng.integers(10, 52, (n, 4))
        ]
    )
    grades = np.array([[F(int(x), 19) for x in row] for row in rng.integers(0, 20, price.shape)])
    books = np.arange(n) // 2 + 3
    chosen = Table(
        books * 100000 + np.arange(n),
        books,
        price,
        grades,
        (grades == 1).astype(int),
        grades == 0,
        np.full_like(price, 5),
        0.1 * price,
        0.08 * price,
        0.01 * price,
    )
    docs = [
        Screen(
            "Who wrote a letter?",
            ["He wrote.", "She wrote.", "Here is the letter.", "Blue."],
            (1, 21, 29, 55),
            p,
        )
        for p in price
    ]
    return chosen, docs


def test_last_answer_only_and_costs_include_both():
    data, _ = synthetic(4)
    start, end = [2, 1, 4, 8], [2, 3, 5, 15]
    actual = effective(data, end, start)
    assert list(actual["calls"]) == [1, 2, 2, 2]
    for i, (s, t) in enumerate(zip(start, end, strict=True)):
        assert actual["f1"][i] == float(data.grades[i, t])
        assert actual["tokens"][i] == data.price[i, t] + (s != t) * data.price[i, s]
        assert actual["seconds"][i] == data.seconds[i, t] + (s != t) * data.seconds[i, s]
        assert actual["output"][i] == (1 + (s != t)) * 5
    with pytest.raises(ValueError):
        effective(data, start, end)
    with pytest.raises(ValueError):
        effective(data, [-2] * 4)
    skipped = effective(data, [-1] * 4)
    assert skipped["answered"].sum() == skipped["tokens"].sum() == skipped["f1"].sum() == 0


@pytest.mark.parametrize("seed", range(7))
def test_pooled_lower_bound_by_complete_enumeration(seed):
    t, _ = synthetic(3, seed)
    solution, proof = pooled(t)
    best = None
    for p in product(range(1, 16), repeat=3):
        value = sum(t.grades[i, s] for i, s in enumerate(p))
        if value < threshold(t):
            continue
        cost = sum(int(t.price[i, s]) for i, s in enumerate(p))
        pair = (cost, -value)
        if best is None or pair < best:
            best = pair
    assert (solution.paid, -solution.utility) == best
    assert proof["below"] is None or proof["below"] < proof["target"]


def test_shared_first_choice_and_oracles():
    t, _ = synthetic(5)
    y = t.f1
    fields = recover({k: targets(y, k) for k in MODELS})
    choice = one(t.price, fields["field"]).choose(int(t.price[:, 15].sum()) * FIRST // 100)
    menu = {}
    for z, row in scenarios(t, fields, choice.index, np.ones_like(y)):
        menu[row["label"], row["pct"]] = z
        assert z["tokens"].sum() == row["budget"] <= row["ceiling"]
    assert len(menu) == 66
    for pct in MORE:
        best = menu["amend_oracle", pct]["f1"].sum()
        for rule in ("answer", "before", "abstain"):
            actual = menu[rule, pct]
            np.testing.assert_array_equal(actual["first"], choice.index)
            assert actual["f1"].sum() <= best + 1e-12
    for pct in CAPS:
        assert menu["field", pct]["f1"].sum() == pytest.approx(menu["oracle", pct]["f1"].sum())
    with pytest.raises(ArithmeticError):
        list(scenarios(t, fields, np.zeros_like(choice.index), np.zeros_like(y)))


def test_paired_frontiers_and_primary_comparisons():
    t, screens = synthetic()
    y = t.f1
    forecasts = {k: targets(y, k) for k in MODELS}
    values = recover(forecasts)
    audit, loss = prediction_error(t, forecasts["edge"], values)
    assert max(x["total"] for x in audit) < 1e-17
    assert max(x["rmse"] for x in loss if x["label"] in ("field", "direct")) < 1e-10
    selected = np.empty(t.n, int)
    for book in set(t.book):
        idx = t.book == book
        limit = int(t.price[idx, 15].sum()) * FIRST // 100
        selected[idx] = one(t.price[idx], values["field"][idx]).choose(limit).index
    plans, receipts = collect(t, values, selected, y, fixed(screens, values), False)
    assert len(plans) == 119 and len(receipts) == len(set(t.book)) * 66
    rows, hulls, differences = summarize(t, plans, draws=131)
    assert len(rows) == 119 and len(hulls) == 132
    assert sum(z["family"] == 4 for z in differences) == 4
    for r in hulls:
        assert r["actual"] <= r["budget"] + 1e-10
        assert r["observed"] == pytest.approx(r["method"] - r["best"])
        # Independent check against every pair of fixed policies
        column = r["price"]
        points = [(a[column], a["f1"]) for a in rows if a["pct"] == 0]
        goal = r["budget"]
        score = max(y for x, y in points if x <= goal)
        for x, a in points:
            for z, b in points:
                if x <= goal < z:
                    score = max(score, a + (b - a) * (goal - x) / (z - x))
        assert score == pytest.approx(r["best"], abs=1e-10)
