import os
import platform
import sys

import numpy as np
import pytest

from src.fans_cpu import ADD, LIBRARY, Library, adversary, batches, release, shift
from src.gauge import unit
from src.vertex_data import D, N


def test_padding_and_shift():
    x, p, q = adversary()
    exact = np.maximum.reduceat(x @ q.T, p[:-1]).mean(axis=1)
    assert np.array_equal(exact, np.resize([-1.0, -0.5], len(p) - 1))
    v = shift(x) @ shift(q).T
    assert v.min() > 0.2
    np.testing.assert_allclose(np.maximum.reduceat(v, p[:-1]).mean(1) - ADD**2, exact)
    naive = np.zeros((64, 11, D), "f")
    for i, (a, b) in enumerate(zip(p[:-1], p[1:], strict=True)):
        naive[i, : b - a] = x[a:b]
    wrong = (naive @ q.T).max(1).mean(1)
    assert np.argmax(exact) != np.argmax(wrong)
    for equal in (True, False):
        scores = np.empty(64)
        for idx, a in batches(x, p, equal):
            scores[idx] = (a @ q.T).max(1).mean(1)
        np.testing.assert_allclose(scores, exact)


@pytest.mark.parametrize("seed", range(3))
def test_no_implicit_zero(seed):
    rng = np.random.default_rng(seed)
    q = unit(rng.standard_normal((N, D)).astype("f"))
    p = np.r_[0, np.cumsum(rng.integers(1, 21, 257))]
    x = unit(rng.standard_normal((p[-1], D)).astype("f"))
    y = np.maximum.reduceat(x @ q.T, p[:-1]).mean(1)
    for equal in (True, False):
        out = np.zeros(len(y))
        seen = []
        for idx, a in batches(x, p, equal):
            out[idx] = (a @ q.T).max(1).mean(1)
            seen.extend(idx.tolist())
        assert sorted(seen) == list(range(len(y)))
        assert np.allclose(out, y, atol=1.0e-6)


@pytest.mark.skipif(
    platform.machine() != "arm64" or sys.platform != "darwin" or sys.version_info[:2] != (3, 12),
    reason="Wheel test is specific to the Apple arm64 reader environment",
)
def test_library():
    pytest.importorskip("maxsim_cpu")
    if os.environ.get("RAYON_NUM_THREADS") != "1":
        pytest.skip("Needs the single-thread clock environment")
    release()
    x, p, q = adversary()
    exact = np.maximum.reduceat(x @ q.T, p[:-1]).mean(1)
    for k in LIBRARY:
        y = Library(x, p, k).full(q)
        assert np.isfinite(y).all() and y.shape == exact.shape
        if k != "variable":
            np.testing.assert_allclose(y, exact, atol=2.0e-6)
