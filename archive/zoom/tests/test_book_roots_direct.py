"""Verify the reduction around the retrieval boundary, including ties."""

import numpy as np
import pytest

from src.book_roots_direct import ADDED, ORIGINAL, W, alternatives, screen, transform
from src.book_roots_read import actual_limit


def sample(seed=20, n=8, m=115):
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, m)).astype("f")
    e = np.column_stack((np.arange(m), r.integers(0, m, size=(m, 3)))).astype("I")
    return x, e


@pytest.mark.parametrize("scale", [0.0, 0.1, 0.65, 8])
def test_screen(scale):
    x, e = sample()
    c = np.clip(scale * x, -2.5, 2.5)
    y = actual_limit(c[:, e], W)
    for k in (3, 32):
        ids, lo, hi, widths, margins, _ = screen(c, e, k)
        check = np.argsort(-y, axis=1, kind="stable")[:, :k]
        assert np.array_equal(ids, check)
        assert np.all((lo <= y) & (y <= hi))
        assert np.all(widths >= k)
        if scale == 0:
            assert np.all(widths == y.shape[1])
            assert np.all(margins == 0)


def test_shared_shift():
    x, e = sample()
    y = actual_limit(x[:, e], W)
    for t in (-1.0, 0.0, 0.9, 1):
        a = transform(x, e, t)
        assert np.array_equal(y >= t, a >= t)
        assert np.allclose(a, np.tanh(x[:, e].astype("d") + 0.45 * t) @ W, atol=1e-14, rtol=0)


def test_contrasts():
    x, e = sample()
    a = 0.65 * ((x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True))
    b = np.clip(a, -2.5, 2.5)[:, e]
    z, checks, proof, _ = alternatives(26, x, b, e)
    assert list(z["labels"]) == list(ORIGINAL + ADDED)
    assert z["orders"].shape == (len(checks), len(x), 32)
    assert [r["k"] for r in proof] == [3, 32]
    assert all(r["ordered_mismatch"] == 0 for r in proof)
    with pytest.raises(ValueError):
        alternatives(26, x, b + 1, e)
    with pytest.raises(ValueError):
        screen(x, e, 0)
