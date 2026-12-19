from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from src.fir import MODES, WRITERS, Work, select
from src.gather import Tokens, normalized
from src.native import extension


@pytest.mark.parametrize("seed", range(16))
def test_exact(seed):
    rng = np.random.default_rng(seed)
    n, m = 1 + 2 * seed, 8 + seed
    q = np.r_[0, np.cumsum(rng.integers(1, 23, n))]
    d = np.r_[0, np.cumsum(rng.integers(1, 106, m))]
    t = Tokens(
        normalized(rng.normal(size=(q[-1], 64))),
        rng.uniform(0.01, 2, q[-1]).astype("f"),
        q,
        normalized(rng.normal(size=(d[-1], 64))),
        d,
    )
    ids = np.array([rng.permutation(m)[:8] for _ in range(n)])
    lens = np.diff(d)[ids]
    a = rng.integers(0, lens)
    b = rng.integers(a + 1, lens + 1)
    y = dict(lengths=lens, question=np.diff(q), head=np.stack((a, b), axis=-1))
    v = t.analyze(y, ids, view="field")
    with ThreadPoolExecutor(seed % 4 + 1) as pool:
        out = Work.issue(pool, t, y, ids).receive()
    assert out.dtype == v.dtype and np.array_equal(out, v)


@pytest.mark.parametrize("shape", [[1, 8, 2, 4], [3, 4, 0, 1], [9, 9, 0, 9], [1, 1, 0, 1]])
def test_field(shape):
    a = np.ones((1, 9, 9), "f") / 3
    b = np.ones((1, 9), "f")
    q = np.array([shape], "i")
    v = extension("gather").analyze(a, b, q, 3)
    y = extension("fir").field(a, b, q)
    assert np.array_equal(v.astype("f"), y)


@pytest.mark.parametrize("shape", [[0, 8, 2, 4], [3, 4, 1, 1], [9, 9, 0, 10], [1, 0, 0, 1]])
def test_bad(shape):
    with pytest.raises(ValueError):
        extension("fir").field(
            np.zeros((1, 9, 9), "f"), np.ones((1, 9), "f"), np.array([shape], "i")
        )


@pytest.mark.parametrize("modes", [MODES, WRITERS])
def test_select(modes):
    rows = [
        dict(stage=k, run=r, seconds=(i + 1) * r if i != 1 else 0.0001, equal=int(i != 1 or r != 2))
        for i, k in enumerate(modes)
        for r in [1, 2, 3]
    ]
    assert [r["method"] for r in select(rows, modes, "stage") if r["chosen"]] == ["serial"]
    rows[4]["equal"] = 1
    assert [r["method"] for r in select(rows, modes, "stage") if r["chosen"]] == [modes[1]]
