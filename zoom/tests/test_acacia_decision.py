from types import SimpleNamespace

import numpy as np

from src.acacia import inventory
from src.acacia_decision import (
    DIRECT,
    MAIN,
    names,
    place,
    predictions,
    row,
    source,
    stack,
    validate,
)
from src.acacia_flow import Q


def test_decisions_grid_membership_and_roundtrip():
    rng = np.random.default_rng(2027)
    a = inventory([[], ["e"], ["a"], ["a", "e"], ["aa"], ["aaa", "a", "e"]])
    v = ((), ((0, 2),), ((0, 8),), ((4, 6),), ((4, 12),), ((7, 90),))
    r = SimpleNamespace(views=v, outcome=a)
    p = rng.integers(0, Q + 1, (6, 12), dtype="i")
    for k in (0, 10, 11):
        assert len(set(names(k))) == 93 and MAIN in names(k)
        assert np.array_equal(source(k)[len(DIRECT) : len(DIRECT) + 6], np.repeat(k, 6))
        x = place(r, predictions(a, p, k))
        validate(r, x, p, k)
        d = stack([x, x])
        restored = row(d, 1)
        for tag in x:
            assert np.array_equal(restored[tag], x[tag])
        h = a.flags().astype("i8")
        for j, i in enumerate(source(k)):
            base = p[:, i].astype("i8")
            new = x["values"][:, j].astype("i8")
            change = np.sum((base - h * Q) ** 2 - (new - h * Q) ** 2, axis=1)
            assert x["lower"][j] == change.min()
