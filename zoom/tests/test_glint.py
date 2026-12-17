from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from src.glimpse import prepare
from src.glint import METHODS, apply, grid, optimize, visible


@pytest.mark.parametrize("seed", range(16))
def test_grid(seed):
    rng = np.random.default_rng(seed)
    q = 24
    p = SimpleNamespace(q=q, books=4, weights=np.repeat(np.eye(4), 6, axis=1) / 6.0)
    n = rng.integers(2, 50, size=q)
    fm = METHODS[seed % len(METHODS)]
    widths = np.minimum(rng.integers(1, 320, size=q)[:, None], [24, 48, 96, 192, 500])

    def data():
        return dict(
            words=widths,
            terminal=(widths == widths[:, -1:]).astype(int),
            postings=np.cumsum(rng.integers(1, 500, size=(q, 5)), axis=1),
            gap=rng.integers(0, 8, size=(q, 5)) / 2.0,
            **{
                k: rng.integers(0, 2, size=(q, 5)).astype(float)
                for k in ("rr", "winner", "top", "hit")
            },
        )

    first, full = data(), data()
    gates = (0.0, 1.5, 2.0, np.inf)
    v = grid(p, first, full, fm, n, gates)
    for y, h in zip(v, product(gates, repeat=4), strict=True):
        d = apply(first, full, fm, n, np.array(h))
        np.testing.assert_allclose(
            y,
            np.r_[
                p.weights @ (d["top"] - full["top"][:, -1]),
                d["words"].sum(),
                d["checks"].sum(),
                d["ns"].sum(),
            ],
            rtol=0,
            atol=1.0e-10,
        )
    best = optimize(p, first, full, fm, n, gates)
    assert best["schedules"] == 256 and best["qualified"] >= 1


def test_filter():
    b = prepare(
        ["bank mine the fox", "mine iron the", "mine steel the", "the glass"],
        lambda d: np.full((len(d.keys), 2), [0.25, 0.04]),
    )
    assert visible(b, "all").all()
    assert visible(b, "p75")[b.index["mine"]]
    assert not visible(b, "p50")[b.index["mine"]]
    assert not visible(b, "content")[b.index["the"]]
    assert visible(b, "both")[b.index["bank"]]
    b.data[b.ptr[b.index["the"]] + 1, 8] = 0.0
    assert visible(b, "content")[b.index["the"]]
    assert not visible(b, "both")[b.index["the"]]
    with pytest.raises(ValueError):
        visible(b, "wrong")
