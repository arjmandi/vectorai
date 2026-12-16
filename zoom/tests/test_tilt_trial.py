from copy import deepcopy

import numpy as np
import pytest

from src.beacon_field import PRICES, SIZE
from src.tilt import FAMILIES, FEES, GOALS, SLOPES, Policy, access, family
from src.tilt_stats import audit, proof
from src.tilt_trial import FIXED, KNOWN, ORDER, plan, serve
from src.verdict_bounds import proof as previous
from src.verdict_policy import COLLECTIONS, PANELS
from tests.test_tilt import example
from tests.test_verdict_stats import artificial


def selected():
    for clock, gate, offset in FAMILIES:
        for j, tag in enumerate(GOALS):
            a = 0 if gate == "start" else 30 + j
            t = 4 if offset else 0
            yield dict(
                family=family(clock, gate, offset),
                clock="source" if clock == "old" else clock,
                gate=gate,
                offset=offset,
                u=2,
                v=32,
                tag=tag,
                met=1,
                fallback=0,
                start=a,
                step=42,
                tilt=t,
                opening=FEES[a],
                fee=PRICES[42],
                bonus=SLOPES[t],
            )


def test_plan():
    data = list(selected())
    assert len(plan(data)) == 190
    data[0]["fee"] += 0.01
    with pytest.raises(ValueError):
        plan(data)
    with pytest.raises(ValueError):
        plan(data[1:])


def test_service():
    x, raw, b = example(35, 21)
    args = Policy("source", 2, 32, "integral", 33, 42, 0)
    static = {k: access(x, args, raw, count=k) for k in range(9)}
    earlier = {k: static[int(k[-1])] if k[-1].isdigit() else access(x, args, raw) for k in KNOWN}
    rules = plan(list(selected()))
    answers, logs = serve("sample", x, rules, raw, earlier)
    assert len(logs) == len(ORDER) == len(answers) == 281
    for name in FIXED:
        assert np.all(SIZE[answers[name].act.mask] == int(name[-1]))
    for k, r in rules.items():
        a = access(x, r, raw)
        np.testing.assert_array_equal(a.act.trace, answers[k].act.trace)
        np.testing.assert_array_equal(a.code, answers[k].code)


def test_prices():
    c, d, a = artificial()
    old = [previous(p, "extended", d, c) for p in COLLECTIONS]
    for name in FIXED:
        orig = "adaptive_" + name[-1]
        a[name] = deepcopy(a[orig])
        for p in PANELS:
            c[p][name] = c[p][orig]
    z = [proof(p, d, c) for p in COLLECTIONS]
    result = audit(z, old, a)
    assert [v["reads"] for v in result["limits"]] == [5.5] * 6
    wrong = deepcopy(z)
    wrong[1]["columns"][-1][0] += 1
    with pytest.raises(ValueError):
        audit(wrong, old, a)
