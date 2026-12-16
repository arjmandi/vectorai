from dataclasses import replace

import numpy as np
import pytest

from src.beacon_search import leaders
from src.lantern import channel
from src.trail_policy import FAMILIES, Setting, execute, grid, labels, signals, verify
from tests.test_beacon_field import sample
from tests.test_lantern_stage import example


def data(seed=77):
    y, z, tables, est, ledger = example(seed, 35)
    a = sample(seed, 35)[3]
    outcomes = signals(y, z, a)
    models = {
        (name, h): channel(est, name, tables[name, False], h)
        for name in ("winner", "source")
        for h in (2, 5, 15)
    }
    return y, z, est, models, ledger, outcomes


@pytest.mark.parametrize("seed", [12, 22, 44])
def test_design(seed):
    y, z, est, models, ledger, outcomes = data(seed)
    rows = []
    for key in FAMILIES:
        options = list(grid(est, models, ledger, outcomes, key, (0.0, 0.125, 1.0), (0, 8)))
        rows.extend(leaders(options))
    assert len(rows) == 144
    verify(y, z, est, models, ledger, outcomes, rows)
    with pytest.raises(ValueError):
        labels(rows[1:])
    wrong = rows.copy()
    wrong[3] = dict(rows[3], tokens=-1)
    with pytest.raises(ValueError):
        verify(y, z, est, models, ledger, outcomes, wrong)


@pytest.mark.parametrize("key", list(FAMILIES))
def test_isolation(key):
    y, z, est, models, ledger, outcomes = data()
    s = Setting(key, late=2, hard=8, step=41)
    truth = outcomes[FAMILIES[key][0]] if s.ideal else None
    mask, trace = execute(y, z, est, models, s, truth)
    paid = ledger.choose(mask)["tokens"]
    np.testing.assert_array_equal(trace.billed, paid)
    with pytest.raises(ValueError):
        execute(y, z, est, models, s, None if s.ideal else outcomes["source"])
    s = replace(s, late=0, hard=0, step=0, full=True)
    mask, trace = execute(y, z, est, models, s, truth)
    assert np.all(mask == 255) and trace is None
