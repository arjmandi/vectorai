import random
from types import SimpleNamespace

import pytest

from experiments.stable_online_cost import practical
from src.stable_risk import counts, extend, extra, group, schedule, selected


def test_class():
    assert [group(i) for i in [1, 5, 6, 8, 9, 10, 511]] == [0, 0, 1, 1, 2, 3, 3]
    assert extend(b"", 0, [11, 17, 18]) == b"\x03" * 11 + b"\x01" * 6 + b"\x00"
    with pytest.raises(ValueError):
        extend(b"", 1, [4])
    with pytest.raises(ValueError):
        schedule([(3, 1)])
    with pytest.raises(ValueError):
        group(0)


def test_inherited():
    q = schedule([(20, 0), (30, 14), (7, 4), (25, 5)])
    assert q[-1]["inherited"] == 1 and q[-1]["risk"] == 1 and q[-1]["paid"] == 25
    assert q[2]["old"] == 0 and q[2]["fresh"] == 1 and q[2]["paid"] == 7


def test_historical_rates():
    rng = random.Random(9987)
    for _ in range(400):
        plans = []
        n = 0
        for _i in range(4):
            new = rng.randrange(1, 3700)
            k = rng.randint(0, min(new - 1, n))
            plans.append((new, k))
            n = new
        stats = practical([range(v) for v, _ in plans], [k for _, k in plans])
        mine = schedule(plans)
        assert sum(t["inherited"] for t in mine) == stats["earlier"]
        assert sum(t["risk"] for t in mine) == stats["any_risk"]
        assert sum(t["old"] != t["fresh"] for t in mine) == stats["terminal"]


def test_records():
    s = ((471, 0), (823, 428), (1542, 780), (2401, 1493))
    c = SimpleNamespace(task="test1", row=45, role="progress", sizes=s)
    assert selected(c) == 1
    data = schedule(s)
    assert data[2]["short"] == 6 and data[2]["paid"] == 762 and data[2]["calls"] == 3
    rows = []
    for m in ("fresh", "existing", "uniform", "online"):
        for i, (n, k) in enumerate(s):
            rows.append(
                dict(
                    role=c.role,
                    level=i,
                    method=m,
                    positions=n,
                    tokens=n - k,
                    blocks=data[i]["calls"],
                    key=0,
                    value=0,
                    logits=0,
                    changed=0,
                    words=0,
                    discrepancy=0,
                    elements=38,
                    vocab=3,
                )
            )
    more = extra(rows, c)
    result = list(counts(more))
    assert len(result) == 2 * 4 * 3
    assert sum(r["example"] for r in more) == 4
    with pytest.raises(ValueError):
        extra(rows + rows[:1], c)
    with pytest.raises(ValueError):
        extra(rows[1:], c)
    rows[-1]["tokens"] = 0
    with pytest.raises(ValueError):
        extra(rows, c)
