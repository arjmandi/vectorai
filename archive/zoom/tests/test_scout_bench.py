import json
from dataclasses import replace

import numpy as np
import pytest

from experiments.yardstick_grade import controls, public
from src.beacon_stats import envelope
from src.channel import unpack_policy
from src.data import OUT
from src.menu_bound import check
from src.overtake_trial import SAME, plan
from src.scout import FIXED
from src.scout_bench import Extended
from src.yardstick_grade import Panel


@pytest.fixture(scope="module")
def panels():
    order = plan(json.loads((OUT / "overtake-settings.json").read_text()))[SAME][0]
    data, _, _ = controls()
    prior = json.loads((OUT / "overtake-fixed.json").read_text())
    old = json.loads((OUT / "yardstick-fixed.json").read_text())
    new = json.loads((OUT / "scout-fixed.json").read_text())
    stored = public()
    with np.load(OUT / "scout-totals.npz") as f:
        extra = dict(f)
    return order, data, prior, old, new, stored, extra


@pytest.mark.parametrize("i", range(6))
def test_more_controls(panels, i):
    order, data, prior, old, new, stored, extra = panels
    k = old[i]["panel"]
    b = Panel.from_store(k, stored, prior, data)
    pair = Extended.from_store(b, extra)
    a = b.task(order)
    z = pair.extend(a)
    totals, shares = pair.audit(a, old[i], z, new[i])
    assert len(z.blocks[0]) == len(FIXED) and abs(sum(r["share"] for r in shares) - 1) < 1e-8
    assert totals["reads"] <= totals["earlier"]
    assert check(z, *unpack_policy(new[i])).exact
    with pytest.raises(ValueError):
        pair.audit(a, old[i], z, dict(new[i], panel="another"))
    (w, keys, after, before), diagnostics = pair.scores(17)
    assert len(diagnostics) == len(keys) == 9 and np.all(after >= before)
    for depth in (0.0, 0.9, 1.0, 2.0, 4.0, 8.0):
        x = np.full(len(w), depth)
        assert np.all(envelope(after, x)[0] >= envelope(before, x)[0] - 1e-14)
    with pytest.raises(ValueError):
        Extended.from_store(replace(b, counts=b.counts[::-1]), extra)
