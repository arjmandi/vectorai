from types import SimpleNamespace

import numpy as np
import pytest

from experiments.last_read import CASES, evaluate_routes
from src.last_grade import complete, limits, metrics, pairs


def test_repeated_addresses():
    meta = SimpleNamespace(
        n=3,
        needed=np.array([2, 2, 1]),
        rows=np.array([0, 0, 1, 1, 2]),
        evid=np.array([0, 0, 1, 2, 4]),
        addr=np.array([1, 4, 0, 1, 2]),
        lengths=np.arange(1, 7),
    )
    ids = np.array([[4, 0], [1, 2], [4, 5]], "u2")
    result = complete(ids, meta)
    np.testing.assert_array_equal(result, [[1, 1, 6], [0, 1, 5], [0, 0, 11]])
    with pytest.raises(ValueError):
        complete(np.zeros((3, 2), "u2"), meta)


def test_same_everywhere():
    n = 21
    x = np.arange(40, 0, -1).astype(float)
    q = np.tile(x, (n, 1))
    inputs = evaluate_routes(q, q, np.ones(40, "i"), {k: 1.0 for k in CASES})
    meta = SimpleNamespace(
        n=n,
        needed=np.ones(n, int),
        rows=np.arange(n),
        evid=np.arange(n),
        addr=np.arange(n),
        lengths=np.ones(40, int),
    )
    a = metrics(inputs, meta, CASES.index((0.05, "live")))
    b = metrics(inputs, meta, CASES.index((0.05, "factor")))
    for k, data in zip((3, 8, 32), a, strict=True):
        assert data["complete"].sum() == min(n, k)
        assert np.all(data["joint"])
        table = limits(data["min_open"], data["exact"], np.full(n, 40), data["opened"], k)
        assert table["lower"] == table["oracle"] == k
    c = pairs(np.repeat([34, 35, 37], 7), a, b, draws=100)
    assert c[0]["value"] == 1 and c[0]["works"] == 2
    assert all(r["value"] == 0 for r in c[4:])
