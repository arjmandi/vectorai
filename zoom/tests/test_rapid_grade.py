from itertools import product

import numpy as np
import pytest

from src.rapid_grade import FIELDS, average, compare, matched, select
from src.rapid_service import BM, OPTIONS, PRIMARY, VARIABLE


def dummy(seed):
    a = np.random.default_rng(seed).random((20, len(OPTIONS), len(FIELDS)))
    a[:, OPTIONS.index(BM), :] = 0
    a[:, OPTIONS.index(BM), 3] = 0.001
    return a


def test_groups():
    a = dummy(0)
    x = average(np.arange(24, 44), a)
    assert len(x) == 19
    assert np.allclose(x[11], (a[11] + a[13]) / 2)
    x1 = [dict(zip(FIELDS, b, strict=True)) for b in x.mean(0)]
    data = {p.name: w for p, w in zip(OPTIONS, x1, strict=True)}
    start = data[PRIMARY.name]
    data[VARIABLE[0].name] = dict(start, positions=0.000001)
    assert select(data)[0]["name"] == VARIABLE[0].name
    data.pop(BM.name)
    with pytest.raises(ValueError):
        select(data)


@pytest.mark.parametrize("seed", range(7))
def test_paired(seed):
    x = dummy(seed)
    x[:, :, 3] += 0.4
    x[:, OPTIONS.index(BM), 3] = 0.001
    rows, t = compare(x, VARIABLE[seed], 100)
    assert len(rows) == 30 and len(t) == 12
    assert all(r["lower"] <= r["lo"] <= r["hi"] <= r["upper"] for r in rows)
    costs = x.mean(0)
    j = OPTIONS.index(VARIABLE[seed])
    for record in matched(costs.reshape(1, *costs.shape).repeat(3, 0), VARIABLE[seed]):
        if record["family"] != "direct":
            continue
        a, b = FIELDS.index(record["price"]), FIELDS.index(record["quality"])
        budget = costs[j, a]
        xys = [(z[a], z[b]) for p, z in zip(OPTIONS, costs, strict=True) if p not in VARIABLE]
        best = max(y for x, y in xys if x <= budget)
        for (c, v), (d, w) in product(xys, repeat=2):
            if c <= budget < d:
                best = max(best, v + (w - v) * (budget - c) / (d - c))
        assert abs(best - record["hull"]) < 1e-10
