import numpy as np
import pytest

from experiments.cone_report import REPEATS, choices, comparisons, estimates


def trial(name="k2p6", **kwargs):
    x = dict(
        split="val",
        method=name,
        eligible=1,
        candidate=1,
        proof=10,
        queries=10,
        agree=10,
        batch=1.0,
        first=0.1,
        reads=12,
        bytes=100,
    )
    x.update(kwargs)
    return x


def test_select_valid_and_proved():
    xs = [
        trial("k4p6", batch=0.7, eligible=0),
        trial("k6p4", batch=0.7, proof=9),
        trial("k2p8", batch=2.0, reads=11),
        trial("k2p4", bytes=91),
        trial(),
    ]
    assert choices(xs) == {"time": "k2p4", "projections": "k2p8"}
    with pytest.raises(ValueError):
        choices(xs[:1])


def test_price():
    xs = [
        trial("matrix", candidate=0, batch=0.6),
        trial("compiled", candidate=0, batch=0.5),
        trial("bend", candidate=0, batch=2),
        trial(),
        trial("k4p4", proof=9, batch=0.3),
    ]
    y = {(x["method"], "batch"): np.full(REPEATS, x["batch"]) for x in xs}
    costs = list(comparisons(xs, y, choices(xs)))
    assert [r["meets"] for r in costs] == [1, 0] and costs[0]["ratio"] == 2
    assert costs[0]["paired_bend"] == REPEATS and costs[1]["paired_win"] == REPEATS


def test_rounds():
    v = [
        dict(book="1", method="x", task=t, round=str(k), slot=0, requests=1, seconds=1.0)
        for t in ("batch", "first")
        for k in range(REPEATS)
    ]
    assert sum(estimates(v, {"1": 1}, {"x"})["x", "batch"]) == REPEATS
    with pytest.raises(ValueError):
        estimates(v[:-1], {"1": 1}, {"x"})
