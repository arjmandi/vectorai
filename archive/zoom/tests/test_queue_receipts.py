from collections import Counter

import numpy as np
import pytest

from src.queue_budget import ALL, order
from src.queue_receipts import WORK, articles, ceiling, paired, report, validate_steps, verify


def fake():
    n = 3
    t = np.column_stack(([3, 5, 4], [0] * n, [2] * n, [1] * n, [20] * n, [3, 5, 4]))
    m = t[:, 0]
    trace = (m + 1).astype(np.uint32)
    raw = np.full((n, 8, 7), np.nan)
    raw[np.arange(n), m] = [0, 2, 1, -1, 0, 1, 20]
    v = dict(
        trace=trace,
        allowed=trace.copy(),
        code=(m * 2 + 1).astype("u1"),
        response=t,
        stop=m,
        paid=raw,
        quoted=np.tile([0, 2, 1, -1, 0, 1.0], (n, 1)),
        ids=np.tile(np.arange(8), (n, 1)),
        order=np.tile(np.arange(8)[::-1], (n, 1)),
    )
    bill = dict(n=3, calls=3, tokens=60, agreed=3, proposals=3, repairs=0)
    return v, bill


def test_private_replay():
    v, bill = fake()
    verify("bound", v, bill)
    x = {k: a.copy() for k, a in v.items()}
    row = paired(v, x)
    assert row["shared"] == 3 and not row["output"] and not row["trace"]
    x["paid"][1, 5, 2] += 1
    x["response"][1, 3] += 1
    row = paired(v, x)
    assert row["changed_raw"] == 1 and row["changed_span"] == 0 and row["reads"] == 1
    with pytest.raises(ValueError):
        verify("bound", x, bill)
    x["response"][1, 3] -= 1
    x["paid"][1, 6] = x["paid"][1, 5]
    with pytest.raises(ValueError):
        verify("bound", x, bill)
    v["code"][0] = 5
    with pytest.raises(ValueError):
        verify("bound", v, bill)


def test_refund():
    bill = dict(
        n=10,
        calls=11,
        agreed=10,
        waves=6,
        proposals=10,
        tokens=220,
        padded=264,
        batches=6,
        repairs=1,
        proposed_tokens=150,
        proposal_pad=160,
        infer=1,
        decode=1,
        proposal=2,
    )
    steps = [
        dict(step=i + 1, count=n, tokens=n * 20, padded=n * 24, batches=1)
        for i, n in enumerate([4, 3, 2, 1, 1])
    ]
    bill["waves"] = bill["batches"] = 5
    validate_steps("queue", bill, steps)
    with pytest.raises(ValueError):
        validate_steps("bound", bill, steps)
    with pytest.raises(ValueError):
        validate_steps("queue", {**bill, "repairs": 0}, steps)
    with pytest.raises(ValueError):
        validate_steps("queue", {**bill, "tokens": 219}, steps)
    steps[0], steps[1] = steps[1], steps[0]
    steps[0]["step"], steps[1]["step"] = 1, 2
    with pytest.raises(ValueError):
        validate_steps("queue", bill, steps)


def alternative():
    rng = np.random.default_rng(744)
    group = np.repeat(np.arange(5), 200)
    n = len(group)
    gold = np.arange(n) % 8
    tail = np.arange(8) == gold[:, None]
    order0 = np.tile(np.arange(8)[::-1], (n, 1))
    records = []
    bills = []
    actual = 0
    for panel in ("part1", "part2"):
        seen = Counter()
        for name in order(panel):
            seen[name] += 1
            q = np.full(n, 1.0)
            if name == "one":
                q[gold >= 6] = 0
            elif name == "queue":
                q[rng.choice(n, 3, replace=False)] = 0
                actual += int((q == 0).sum())
            t = np.column_stack(
                (gold, np.zeros(n, int), np.ones(n, int), np.ones(n, int), np.full(n, 15), gold)
            )
            v = articles(group, t, t, gold, q, q, tail, order0)
            b = dict(panel=panel, method=name, rep=seen[name])
            records.extend(dict(**b, **r) for r in v)
            total = dict.fromkeys(WORK, 0.0)
            total.update(
                total={
                    "queue": 8 + seen[name],
                    "one": 2,
                    "length": 1,
                    "bound": 1,
                    "independent": 21,
                }.get(name, 30),
                calls=n,
                tokens=15 * n,
            )
            bills.append(dict(**b, **total, n=n))
    assert set(seen) == set(ALL) and actual == 12
    return records, bills


def test_pooled_tie_and_qualification():
    rows, services = alternative()
    values = report(rows, services, panels=("part1", "part2"), draw_count=300)
    summary = next(
        r for r in values["summary"] if r["method"] == "queue" and r["panel"] == "pooled"
    )
    assert summary["n"] == 2000 and summary["f1"] == pytest.approx(0.997)
    assert summary["passed"] and not summary["strict"]
    assert summary["late_n"] == summary["hard_n"] == 1250
    assert summary["total"] == 19
    assert summary["fast"] == 18 and summary["slow"] == 20
    item = {r["criterion"]: r for r in values["choice"] if r["panel"] == "pooled"}
    assert item["any"]["competitor"] == "one"
    assert item["passed"]["competitor"] == "independent" and item["passed"]["success"]
    assert item["passed"]["speed"] == pytest.approx(42 / 19)
    assert not item["strict"]["success"]
    a = rows[-1]
    with pytest.raises(ValueError):
        report([*rows[:-1], {**a, "cost": 0}], services, panels=("part1", "part2"), draw_count=2)


def test_component_bound():
    a = dict(total=100, reading=70, ranking=30)
    assert ceiling("reading", a, 40)["necessary"] == 7
    assert not ceiling("ranking", a, 40)["feasible"]
    assert not ceiling("reading", a, 30)["feasible"]
