import json
from dataclasses import replace

import numpy as np
import pytest

from experiments.overtake_select import PATH
from src.overtake import Reader, fit
from src.overtake_trial import ALL, BENCH, MATCH, ORDER, PRIMARY, plan, serve
from tests.test_overtake import Visible
from tests.test_tilt import example


def test_decisions():
    rows = json.loads(PATH.read_text())
    program = plan(rows)
    assert len(ALL) == len(set(ALL)) and len(BENCH) == 108
    assert PRIMARY in program and all(k in program for k in MATCH)
    x, raw, book = example(2543)
    r = Reader(Visible(x, 20, False), fit(raw, book.truth[:, 1::2]))
    inputs = {t.view: r for t, _ in program.values()}
    acts, log = serve("fixture", inputs, program, raw)
    assert tuple(acts) == ORDER and [v["method"] for v in log] == list(ORDER)
    assert all(v["different_set"] <= v["reordered"] <= v["changed_steps"] for v in log)
    bad = list(rows)
    bad[0] = {**rows[0], "name": "unknown"}
    with pytest.raises(ValueError):
        plan(bad)
    with pytest.raises(ValueError):
        plan(rows[::-1])


@pytest.mark.parametrize("seed", range(7))
def test_change(seed):
    x, raw, book = example(386 + seed)
    r = Reader(Visible(x, seed, False), fit(raw, book.truth[:, 1::2]))
    rows = json.loads(PATH.read_text())
    p = plan(rows)["match_field"][0]
    for mode in ("source", "time"):
        result = r.replay(raw, replace(p, rule=mode))
        from src.overtake_trial import changes

        assert not changes(r, p, result)["reordered"]
        assert np.all(result.act.billed >= 0)
