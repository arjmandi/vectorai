import numpy as np
import pytest

from experiments.birch_select import cost, select
from experiments.birch_views import audit
from src.birch import METHODS, SHAPES
from src.sparse_budget import Budget


def test_reorder():
    g = np.random.default_rng(174)
    a = g.normal(size=(11, 32))
    w = g.integers(10, 513, size=a.shape, dtype="i4")
    b = Budget(a, -a, w)
    for k in METHODS:
        c = cost(b, w, k)
        assert not c[:, 0].any()
        assert c.dtype == np.int64
        for n in (1, 3, 7, 32):
            for i, u in enumerate(w):
                assert c[i, n] == SHAPES[k].work(u[b.order[i, :n]]).sum()


def test_select():
    shape = (16, len(METHODS), 30, 32)
    a = np.full(shape, 1.0)
    z = dict(initial=a, reply=a, bill=np.full(shape, 192, "i4"))
    hits = np.zeros((*shape[:-1], 33, 3), bool)
    # A two-layer reader with two calls uses less arithmetic than the teacher or the other
    # compact readers with a single call. A primary must still meet the required quality.
    hits[:, :, :, 1:] = True
    hits[:, METHODS.index("mr2"), :, 1:] = False
    hits[:, METHODS.index("tiny"), :, 1] = False
    rows, out = select(z, hits)
    assert out["primary"] == ["tiny", "fixed2"]
    assert out["winners"]["released"] == out["primary"] and len(rows) == 4407
    assert len(out["choices"]) == 13


def test_initial_consistency():
    n = len(METHODS)
    z = dict(
        initial=np.ones((n, 30, 32)),
        reply=np.ones((n, 30, 32)),
        bill=np.ones((n, 30, 32), "i4"),
        starts=np.zeros((n, 30, 33, 3), "i4"),
        gain=np.zeros((n, 30, 33, 3), "i8"),
    )
    audit(z, 500)
    z["starts"][-1, 4, 0, 0] = 1
    with pytest.raises(ValueError):
        audit(z, 500)
