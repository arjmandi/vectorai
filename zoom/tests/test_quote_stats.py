import numpy as np
import pytest

from src.conduit import uncertainty
from src.native import extension
from src.pointer import anchors


def examples(m):
    n = 21
    rng = np.random.default_rng(m)
    x = rng.normal(size=(n, m, 3)).astype("f2") * 3
    lengths = rng.integers(1, m + 1, n, dtype=np.int32)
    lengths[:4] = m
    x[0] = 0
    x[1] = np.floor(x[1])
    x[2] = rng.integers(-40, 41, x[2].shape)
    if m > 30:
        x[3, :, 0] = 0
        x[3, :, 1] = 0
        x[3, -1, 0] = 70
        x[3, 0, 1] = 70
    x[np.arange(m)[None, :] >= lengths[:, None]] = -1e4
    return x, lengths


@pytest.mark.parametrize("m", [1, 2, 7, 29, 30, 31, 59, 60, 61, 72, 263, 384, 512])
def test_equal_maximum_and_close_features(m):
    x, lengths = examples(m)
    original = anchors(x)
    a = uncertainty(x, lengths, original)
    call = extension("quote_stats").stats
    b, g = call(x.astype("f"), lengths)
    c, h = call(x.astype("f"), lengths, 30, True, True)
    np.testing.assert_array_equal(b, c)
    np.testing.assert_array_equal(b[:, :2], original[:, :2])
    np.testing.assert_allclose(b, original, atol=1e-12, rtol=0)
    np.testing.assert_allclose(g, a, atol=3e-6, rtol=2e-6)
    np.testing.assert_allclose(h, a, atol=3e-6, rtol=2e-6)
    np.testing.assert_allclose(g[:, [0, 12]], h[:, [0, 12]], atol=1e-6, rtol=1e-6)
    assert np.all(g[:, 0] <= g[:, 2] + 1e-6)
    assert np.all(g[:, 2] <= 1 - g[:, 3] + 1e-6)


@pytest.mark.parametrize("width", [1, 2, 3, 7, 16, 30, 47, 63, 128, 512])
def test_other_window_widths(width):
    x, sizes = examples(70)
    call = extension("quote_stats").stats
    b, g = call(x.astype("f"), sizes, width)
    c, h = call(x.astype("f"), sizes, width, True, True)
    p, _ = call(x.astype("f"), sizes, width, False)
    np.testing.assert_array_equal(b, c)
    np.testing.assert_array_equal(b, p)
    np.testing.assert_allclose(anchors(x, width), b, atol=1e-12, rtol=0)
    np.testing.assert_allclose(g, h, atol=3e-6, rtol=2e-6)


def test_ties_with_large_endpoint_roundoff():
    x = np.array([[[40, 0, 1], [0, 2**-23, 0]]], dtype="f")
    proposal, _ = extension("quote_stats").stats(x, np.array([2], "i"))
    assert tuple(proposal[0, :2]) == (0, 1)
    assert proposal[0, 4] == 0


def test_reject_out_of_range():
    call = extension("quote_stats").stats
    x = np.ones((1, 2, 3), "f")
    for value in (0, -1, 3):
        with pytest.raises(ValueError):
            call(x, np.array([value], "i"))
    for v in (np.nan, np.inf, 1e4):
        x[0, 0, 0] = v
        with pytest.raises(ValueError):
            call(x, np.array([2], "i"))
