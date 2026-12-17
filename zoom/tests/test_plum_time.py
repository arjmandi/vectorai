from dataclasses import replace

import numpy as np
import pytest

from experiments.common import tokens
from src.plum import BITS, MEASURES, READERS, RULES, TEMPERATURE, Source
from src.plum_data import Offers
from src.plum_time import METHODS, audit, build, controls, schedule, short, solve


def test_orders():
    assert schedule(1) == schedule(5)[:1]
    assert len(set(schedule(5))) == 5
    with pytest.raises(ValueError):
        schedule(6)
    with pytest.raises(ValueError):
        controls([])


@pytest.mark.parametrize("seed", range(7))
def test_time_full_address(seed):
    rng = np.random.default_rng(seed)
    n = 11
    docs = ["Cat a cat", "A the", "Sky sky bird fog noise"]
    spans = np.array(
        [[0, 3], [4, 5], [6, 9], [0, 1], [2, 5], [0, 3], [4, 7], [8, 12], [13, 16], [17, 22]]
    )
    ptr = np.array([0, 3, 5, 10])
    pages = np.array([2, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2])
    y = rng.integers(-2, 3, (n, 5, 4, 2)).astype("f")
    absent = (np.arange(4)[None, None, :] >= np.diff(ptr)[pages, None, None]) | (
        (rng.random((n, 5, 4)) < 0.25) & (np.arange(4) > 0)
    )
    y[absent] = -np.inf
    w = Offers(pages, np.ones((n, 5, 2)), y, np.ones((n, 4, 2)), spans, ptr)
    lib, fees = build(w, range(3), docs, tokens)
    assert min(fees.values()) > 0
    temp = controls(
        [
            dict(reader=r, rule=v, temperature=rng.choice(TEMPERATURE))
            for r in READERS
            for v in RULES
        ]
    )
    base = np.empty((n, 5, 7, len(BITS)))
    records = dict(
        picks=np.full((*base.shape, len(RULES), 2), -1), info=np.zeros((*base.shape, len(MEASURES)))
    )
    for p, s, ix, a in w.batches():
        src = Source.make(docs[p], s, tokens)
        choice, info = src.sweep(a.reshape(-1, len(s), 2))
        records["picks"][ix] = choice.reshape(len(ix), 5, *choice.shape[1:])
        records["info"][ix] = info.reshape(len(ix), 5, *info.shape[1:])
    for name in METHODS:
        for depth in BITS:
            for got, want in zip(
                solve(w, lib, temp, name, depth), audit(records, temp, name, n, depth), strict=True
            ):
                np.testing.assert_array_equal(got, want)
        for actual, expected in zip(
            solve(short(w, 3), lib, temp, name), audit(records, temp, name, 3), strict=True
        ):
            np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError):
        solve(replace(w, scores=np.full_like(w.scores, -np.inf)), lib, temp, "word")
