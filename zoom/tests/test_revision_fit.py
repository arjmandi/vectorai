from dataclasses import replace

import numpy as np
import pytest

from experiments.revision_fit import examples, fit_pair, holdouts, predict
from src.enumeration import Example, Request
from src.revision_inputs import Design, entry


def test_holdout():
    data = [
        Example("k" + str(i), Request(("question", str(i)), ("document", str(i % 340))), ())
        for i in range(680)
    ]
    folds = holdouts(data)
    assert np.array_equal(folds[:340], folds[340:])
    assert set(folds) == set(range(5))
    assert np.array_equal(holdouts([replace(r, tags=(0, 1)) for r in data]), folds)
    with pytest.raises(ValueError):
        examples("test")


def test_no_fit_leakage():
    rows = []
    for i in range(30):
        x = Request(("who",), ("Tom", "and", "Ada", "at", str(i)))
        rows.append(entry(x, [np.random.default_rng(i).normal(size=(5, 2))]))
    design = Design.from_rows(rows)
    selected = np.arange(len(rows)) % 2 == 0
    gold = [set(r.menu.names) if i % 4 == 0 else set() for i, r in enumerate(rows)]
    spoiled = [g if keep else {"impossible"} for g, keep in zip(gold, selected, strict=True)]
    p = [
        predict(fit_pair(design, design.labels(y), selected), design, ~selected)
        for y in (gold, spoiled)
    ]
    assert set(p[0]) == set(np.flatnonzero(~selected))
    for k in p[0]:
        assert np.array_equal(p[0][k].p, p[1][k].p)
        assert p[0][k].e == p[1][k].e
