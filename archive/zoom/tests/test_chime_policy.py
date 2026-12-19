import numpy as np
import pytest

from src.chime_fit import Chance, Observation, fit
from src.chime_policy import (
    SELECT,
    Rule,
    choose,
    configurations,
    grid,
    reader,
    verify,
)
from src.lantern import channel
from tests.test_lantern_stage import example


def sample(tmp_path):
    y, raw, prior, est, ledger = example(241, 29)
    source = np.arange(8) == np.arange(len(raw))[:, None] % 8
    fit(y, raw, source, tmp_path, 5)
    keys = ("winner", "source")
    tables = {(k, h): channel(est, k, prior[k, False], h) for k in keys for h in (2, 5, 15)}
    view = Observation(y, tables, Chance(tmp_path))
    return est, view, raw, ledger


def enrollment(est, view, raw, ledger):
    times = {name: view.replay(name, "direct", raw) for name in ("source", "winner")}
    chosen = []
    for family in SELECT:
        table = list(grid(est, times, ledger, family, (0.0, 0.125, 0.5), (0, 8)))
        chosen.extend(choose(table))
    verify(est, view, raw, times, ledger, chosen)
    return chosen


def test_select(tmp_path):
    est, view, raw, ledger = sample(tmp_path)
    chosen = enrollment(est, view, raw, ledger)
    rules = configurations(chosen)
    assert len(chosen) == 72 and len(rules) == 160
    with pytest.raises(ValueError):
        configurations(chosen[1:])
    for name, g in rules.items():
        if not name.startswith("fixed_"):
            continue
        masks, x = reader(est, view, raw, g)
        hidden = raw.copy()
        hidden[(masks[:, None] & (1 << np.arange(8))) == 0] = np.nan
        repeat = reader(est, view, hidden, g)[1]
        assert np.array_equal(x.trace, repeat.trace)
        assert np.array_equal(x.billed, ledger.choose(masks)["tokens"])


def test_invalid():
    with pytest.raises(ValueError):
        Rule("winner_full").transfer()
    with pytest.raises(ValueError):
        Rule("unknown").checked()
