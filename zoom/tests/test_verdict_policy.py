from types import SimpleNamespace

import numpy as np
import pytest

from src.beacon import locate, strength
from src.beacon_field import BITS, PRICES, SIZE, Benefit
from src.fusion_policy import Setting
from src.rank_forecast import opening
from src.verdict import FAMILIES
from src.verdict_policy import MAIN, NEW, ORDER, TAGS, serve, settings
from tests.test_verdict import sample


def selected():
    return [
        dict(
            family=k,
            tag=t,
            met=int(k != "inside" or t != "target"),
            fallback=int(k == "inside" and t == "target"),
            fee=PRICES[27],
            step=27,
            u=2,
            v=8,
        )
        for k in FAMILIES
        for t in TAGS
    ]


@pytest.mark.parametrize("seed", range(4))
def test_serve(seed):
    y, raw, law = sample(seed + 87, 21)
    n = len(raw)
    p = law.prior / law.prior.sum(1, keepdims=True)
    order = opening(y)
    est = SimpleNamespace(
        pointer=locate(y), source=p, winner=p, order=order, field=lambda *_: Benefit(p, np.zeros(n))
    )
    view = SimpleNamespace(y=y, chance=lambda name, mode, i, j, reply: p[i, j])
    charge = Setting("source_time_paid", 2, 32, -1, 42)
    a, logs = serve("small", y, raw, est, law, settings(selected()), view, charge)
    assert len(logs) == len(a) == len(ORDER) == 129
    assert np.all(a["inside_target"].act.mask == 255)
    assert np.array_equal(a["inside_target"].code, a["retrieval_8"].code)
    for k in NEW:
        assert np.array_equal(a[k].act.trace, a[k[8:]].act.trace)
    for k in ("retrieval_0", "retrieval_8", "locator_4", MAIN, "same_fixed"):
        v = a[k]
        seen = BITS[v.act.mask]
        p = np.where(seen, strength(y, raw), -np.inf).argmax(1)
        np.testing.assert_array_equal(v.code, np.where(v.act.mask > 0, 2 * p + 1, 2 * locate(y)))
        row = logs[ORDER.index(k)]
        assert row["old_unread"] + row["old_paid"] + row["new"] == n
        assert row["reads"] == SIZE[v.act.mask].sum()


def test_plan():
    data = selected()
    with pytest.raises(ValueError):
        settings(data[:-1])
    with pytest.raises(ValueError):
        settings([*data, data[1]])
    data[8]["fee"] = 0.17
    with pytest.raises(ValueError):
        settings(data)
