import numpy as np
import pytest

from experiments.spruce_report import COSTS, REPEATS, collect, rates


def fixture():
    audit = [
        dict(
            book="17",
            initial=960,
            read=60,
            plan_values=30 * (40 * 32 + 20 + 300),
            location_inputs=56 * 960 + 103 * 60,
            reply_rows=20,
            syntax_rows=80,
            reply_inputs=20 * 46,
            syntax_inputs=80 * 34,
            predictions=2140,
        )
    ]
    receipt = dict(
        rounds=np.array([[2] * 30]), count=np.array([[2] * 30]), tokens=np.array([[250] * 30])
    )
    rows = []
    for f in (0, 1):
        for rep in range(REPEATS):
            p = {
                k: float(v / (1 + f)) for k, v in zip(COSTS, (28, 1, 2, 3, 4, 5, 6, 7), strict=True)
            }
            rows.append(
                dict(
                    book="17",
                    fast=f,
                    repeat=rep,
                    slot=(f + rep) % 2,
                    pairs=60,
                    rounds=2,
                    tokens=7500,
                    syntax=80,
                    reply=20,
                    calls=60,
                    solves=60,
                    waves=1,
                    output="ff" * 32,
                    **p,
                )
            )
    return rows, audit, [dict(book="17", passages=300)], receipt


def test_costs():
    a, b = collect(*fixture())
    assert b["phrase_rows"] == 100
    a[:, 0, 0] *= 3
    a[:, 0, 2] *= 0.25
    a[0, 0, 1, 1:] = a[0, 0, 1, 1:][::-1]
    result = rates(a, np.ones((10, 1)))
    assert result[0]["ratio"] == result[0]["ratio_low"] == result[0]["ratio_high"] == 2
    assert result[1]["ratio"] == 14
    assert result[len(COSTS)]["ratio"] != 2


@pytest.mark.parametrize(
    "k,v", [("slot", 1), ("seconds", 20), ("output", "00" * 32), ("calls", 61)]
)
def test_receipt(k, v):
    x = fixture()
    x[0][0][k] = v
    with pytest.raises(ValueError):
        collect(*x)
