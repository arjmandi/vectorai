import numpy as np
import pytest

from src.dice import kernels
from src.dice_trial import CHAINS, accuracy, adaptive, full, measurement, subset


def fixture():
    p = np.array([0, 5, 12, 48])
    w = np.zeros((48, 30), dtype=np.int32)
    w[0, 0] = 1
    w[5, 0] = 1
    w[11, 0] = 1
    w[12, 29] = 7
    return w, p


@pytest.mark.parametrize("chain", CHAINS)
def test_refine_with_ties(chain):
    w, p = fixture()
    res, meta = full(w, p)
    assert np.array_equal(res[:, 2], [1, 2, 1])
    v, stats = adaptive(w, p, kernels(), chain)
    assert stats["exact"] >= 1 and stats["attempts"] > 3
    assert np.array_equal(v, res[:, :2])
    assert meta["bytes"] == (len(w) + 3) * 30 * 8


def test_reorder():
    w, p = fixture()
    z, b = subset(w, p, [2, 0])
    x, _ = full(w, p)
    y, _ = full(z, b)
    np.testing.assert_array_equal(x[[2, 0]], y)


def test_tamper():
    w, p = fixture()
    ref, _ = full(w, p)
    out, _ = measurement(kernels()["dense"], w, p, 1)
    assert accuracy(out, ref, p)["certified"] == 2
    out[0, :2] += [1, 1]
    with pytest.raises(ValueError):
        accuracy(out, ref, p)
