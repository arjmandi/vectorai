import numpy as np
import pytest

from src.vertex_data import D, N, score, titles


@pytest.mark.parametrize("block", [1, 7, 32, 104])
def test_maxsim(block):
    r = np.random.default_rng(42)
    lens = r.integers(1, 8, size=795)
    p = np.r_[0, lens.cumsum()]
    x = r.normal(size=(p[-1], D)).astype("f2")
    q = r.normal(size=(4, N, D)).astype("f")
    y = score(q, x, p, block)
    z = np.stack([np.maximum.reduceat(v @ x.astype("f").T, p[:-1], axis=1).sum(0) for v in q])
    np.testing.assert_allclose(y, z, atol=2e-4)
    for bad in (p[1:], p[:-1], np.r_[0, p]):
        with pytest.raises(ValueError):
            score(q, x, bad)


def test_disjoint():
    assert titles("train") + titles("val") + titles("test") == tuple(range(44))
    with pytest.raises(ValueError):
        titles("test2")
