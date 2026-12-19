import numpy as np
import pytest

from src.azalea_model import align, base_features, regional, span_features, teach
from src.azalea_scope import Guard
from src.guten_clauses import Clauses
from src.guten_features import Features


def example():
    a = np.array([[0, 3], [2, 4], [4, 6], [1, 5], [1, 7], [5, 7]])
    g = np.array([0] * 3 + [1] * 3)
    c = Clauses(a, g, np.array([3, 3]), ("column",), np.arange(6).reshape(6, 1))
    v = np.arange(4 * 3 * 4, dtype="f").reshape(4, 3, 4)
    d = dict(
        ids=np.array([[0, 1]]),
        lo=np.array([[1, 4]]),
        hi=np.array([[5, 8]]),
        left=np.array([[1, 4]]),
        right=np.array([[5, 8]]),
        reply_modern=np.array([[1.0, 2.0]]),
        coords=np.array([[[1, 3], [5, 6]]]),
    )
    z = dict(
        keep=np.array([[0]]),
        lo=np.array([1]),
        hi=np.array([5]),
        reference=np.array([1.0]),
        score=np.array([1.01]),
        ptr=np.array([0, 4]),
    )
    slot = align(z, d, v)
    guard = Guard.make("It is not open. I found that.".split())
    return c, v, d, z, slot, guard


def test_span_and_control():
    c, v, d, z, slot, guard = example()
    rows = np.array([0, 0])
    cols = np.array([0, 1])
    raw = base_features(c, guard, ["Why now?"], rows)
    frames = [span_features(c, rows, cols, slot, z, v, mode, raw) for mode in ("direct", "joint")]
    x, y = frames
    assert x.names == y.names
    p = x.names.index("word_inside_inside")
    assert x.x[0, p] == np.mean(v[:2, 0, 0])
    assert y.x[2, p] == v[3, 2, 0]
    assert x.x[0, x.names.index("pay_after")] == 1
    assert np.array_equal(x.x[3:], y.x[3:])
    assert x.x[3:, p].sum() == 0
    v[:, 1:] *= -999
    baseline = span_features(c, rows, cols, slot, z, v, "direct", raw)
    np.testing.assert_array_equal(x.x, baseline.x)


def test_region_features_and_disagreement():
    c, v, d, z, slot, guard = example()
    basic = Features(("zero",), np.zeros((1, 2, 1)), None, None, None, None)
    a = regional(z, d, v, slot, "direct", basic)
    b = regional(z, d, v, slot, "joint", basic)
    assert a.names == b.names and a.x.shape == b.x.shape
    assert a.x[0, 0, a.names.index("az_inside_mean")] == np.mean(v[:, 0, 0])
    np.testing.assert_array_equal(a.x[0, 1], b.x[0, 1])
    z["lo"] += 1
    with pytest.raises(ValueError):
        align(z, d, v)


def test_two_geometries():
    c, *_ = example()
    actual = np.array([[2, 4], [1, 5]])
    first = teach(c, actual, "near")
    exact = teach(c, actual, "exact")
    assert np.allclose(exact.y.reshape(2, -1).sum(1), 1)
    assert (exact.y[[1, 3]] > first.y[[1, 3]]).all()
    with pytest.raises(ValueError):
        teach(c, actual, "other")
