from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_tally_choice import example

from src.rungs import METHODS
from src.rungs_policy import Queue, key, keys
from src.rungs_signals import (
    BASE_COLUMNS,
    SUPPORT,
    columns,
    entry,
    next_prices,
    order,
    signal,
)
from src.tally_choice import Decision


def fake_encode(x):
    return SimpleNamespace(pieces=[np.zeros(len(x.words) + 5)], offset=4)


@pytest.mark.parametrize("seed", range(16))
def test_visible(seed, monkeypatch):
    monkeypatch.setattr("src.rungs_signals.encode", fake_encode)
    rng = np.random.default_rng(seed)
    n = 1 + seed % 10
    q = example(n)
    data = rng.normal(size=(3, n, 2)), rng.normal(size=(3, 4))
    choices = {f"count{i}": Decision(i, 2, trust=0.5) for i in (4, 8, 12)}
    x, y, labels, folds = columns([q], [data], choices, training=True)
    assert labels.shape == (1, 3, 4) and 0 <= folds[0] <= 4
    clean = replace(q, tags=())
    a = signal(choices["count4"], clean.x, data[0][0], data[1][0])
    assert tuple(order([q, clean])) == (0, 1)
    assert a.values[0] == pytest.approx(x[0, BASE_COLUMNS])
    assert a.menu == choices["count4"].decide(clean.x, data)
    with pytest.raises(ValueError):
        columns([q], [data], choices, training=False)
    for t in (0, 1):
        for v in data:
            v[2 if t == 0 else 1].fill(np.nan if t == 0 else 5.0)
        x1, y1, b, d = columns([clean], [data], choices, training=False)
        assert not len(b) and not len(d)
        np.testing.assert_array_equal(x1, x)
        if t == 0:
            np.testing.assert_array_equal(y1, y)


@pytest.mark.parametrize("seed", range(8))
def test_routing(seed):
    rng = np.random.default_rng(seed)
    n = 56
    x = rng.random(size=(n, 30))
    x[:, 0] = rng.integers(30, 600, n)
    y = rng.random(size=(n, 8))
    first = rng.normal(size=(n, len(SUPPORT) + 3))
    c, h, prior = entry(x, first)
    late = next_prices(x, y, rng.normal(size=(n, 2)))
    assert np.all(h["index"] >= h["mean"] - 1e-10)
    queue = Queue(rng.permutation(n), c, h, late, prior)
    for name in METHODS:
        z, receipt = queue.decide(16, 500, name)
        assert ((z + 1) @ c) <= 1.5 * c.sum()
        assert sum(r["paid"] for r in receipt) == z @ c
        assert sum(r["n"] for r in receipt) == n
        assert all(r["unused"] >= 0 for r in receipt)
    assert len({key(*t) for t in keys()}) == len(keys())
