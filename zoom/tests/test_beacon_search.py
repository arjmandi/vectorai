from dataclasses import replace

import numpy as np
import pytest

from src.beacon_field import PREFIX
from src.beacon_panel import build, result_table
from src.beacon_search import (
    CAPPED,
    MODES,
    PRICES,
    RULES,
    Setting,
    as_rule,
    cells,
    controls,
    grid,
    leaders,
    plan,
    serve,
)
from tests.test_beacon_field import model, sample


@pytest.mark.parametrize("key", list(MODES))
def test_grid(key):
    values = sample(2, 90)
    ledger = build(*values)
    y = values[0]
    estimates = model(y)
    prices = PRICES[::14]
    rows = list(grid(ledger, estimates, key, prices, (0, 8)))
    wins = list(leaders(rows))
    assert len(wins) == 6
    for row in wins:
        choice = as_rule(row)
        labels = serve(choice, y, estimates)
        tests = result_table(ledger, labels[None])
        for k, r in tests.items():
            assert np.isclose(r[0], row[k], atol=1e-12, rtol=0)
        if row["tag"] in RULES:
            assert row["met"] and row["worst"] >= -RULES[row["tag"]]
        elif row["met"]:
            assert row["reads"] <= CAPPED[row["tag"]]
    for settings, schedules in cells(estimates, key, prices, (0, 2)):
        for v, r in zip(settings, schedules, strict=True):
            assert np.array_equal(serve(v, y, estimates), r)
            if isinstance(MODES[key][1], int):
                assert np.isin(r, PREFIX).all()
                assert np.unique(r).size <= MODES[key][1]


def test_frozen_selection_and_controls():
    values = sample(9, 65)
    y = values[0]
    h = model(y)
    ledger = build(*values)
    choices = []
    for key in MODES:
        choices.extend(leaders(list(grid(ledger, h, key, (0,), (0,)))))
    assert len(plan(choices)) == 84
    with pytest.raises(ValueError):
        plan(choices[:-1])
    with pytest.raises(ValueError):
        plan(choices[1:] + choices[1:2])
    for c in controls():
        r = serve(c, y, h)
        assert np.all((0 <= r) & (r < 256))


def test_order():
    s = Setting("prefix2", late=8, hard=2, menu="18").validate()
    for change in (
        dict(late=3),
        dict(step=-1),
        dict(menu="11"),
        dict(menu="28", family="direct"),
        dict(family="uniform", late=2, menu=""),
        dict(family="bad"),
        dict(menu="12", full=True),
    ):
        with pytest.raises(ValueError):
            replace(s, **change).validate()
    a = dict(family="field", reads=0.5, f1=0.9, worst=-0.03)
    b = dict(family="field", reads=0.9, f1=0.91, worst=-0.04)
    c = dict(family="field", reads=1.2, f1=0.96, worst=-0.025)
    d = list(leaders([a, b, c]))
    assert d[0]["met"] == 0 and d[0]["reads"] == 1.2
    assert d[3]["met"] and d[3]["reads"] == 0.5
    assert d[4]["met"] and d[4]["reads"] == 0.9
    assert not list(leaders([c]))[3]["met"]
