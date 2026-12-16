from dataclasses import replace

import numpy as np
import pytest

from src.outside_data import TEMP, Frame, Targets, Text, crop, gold, placement, pointer
from src.windows import Windows


def toy():
    q = Text(np.arange(11, 23), pointer([2, 1, 3, 6]))
    d = Text(np.arange(20, 112), pointer([35, 3, 54]))
    ii, jj = np.array([3, 1, 0, 2, 1]), np.array([2, 0, 1, 0, 2])
    f = Frame(q, d, ii, jj, pointer(d.lengths(jj)))
    return f, np.array([2, 3, 0, 1, 4]), np.array([0, 7, 0, 3, 12]), np.array([32, 8, 24, 32, 15])


def test_batch():
    f, take, start, caps = toy()
    b = f.pack(take, start, caps)
    np.testing.assert_array_equal(b.size, [3, 8, 24, 32, 15])
    assert b.ids.shape == (5, 40)
    for k, i in enumerate(take):
        nq, nd = f.i[i], f.j[i]
        q = f.q.token[f.q.ptr[nq] : f.q.ptr[nq + 1]]
        d = f.d.token[f.d.ptr[nd] : f.d.ptr[nd + 1]][start[k] : start[k] + caps[k]]
        words = [101, *q, 102, *d, 102]
        pad = [0] * (40 - len(words))
        np.testing.assert_array_equal(b.ids[k], words + pad)
        np.testing.assert_array_equal(b.types[k], [0] * (len(q) + 2) + [1] * (len(d) + 1) + pad)
        np.testing.assert_array_equal(b.ids[k, b.visible[k]], d)
        assert f.ptr[i] == b.signal[k]
        np.testing.assert_array_equal(
            b.regions(take)[k], [k, len(q) + 2, len(words) - 1, i, start[k]]
        )
    assert all(t.dtype == np.int32 for t in b.arrays())


def test_gold():
    coords = np.array([[0, 2], [4, 6], [9, 13], [15, 17], [2, 4]])
    y = gold(
        [0, 0, 1, 1, 0],
        np.array([[[4, 13]], [[5, 15]], [[1, 4]], [[2, 4]], [[-1, -1]]]),
        coords,
        [0, 4, 5],
    )
    np.testing.assert_array_equal(y, [[1, 2], [-1, -1], [-1, -1], [0, 0], [-1, -1]])


@pytest.mark.parametrize("scale", [0.0, 1.0, 7.0, 50.0, 500.0])
def test_location(scale):
    pytest.importorskip("pybind11")
    f, _, _, _ = toy()
    hint = np.random.default_rng(998).normal(size=(f.ptr[-1], 3)).astype("f") * scale
    x = placement(f, hint)
    for i in range(len(f.i)):
        u = hint[f.ptr[i] : f.ptr[i + 1]]
        for k, w in enumerate((32, 48, 64, 96)):
            v = Windows.posterior(u, temp=1.7)
            expected = v.best(w, 10, 1)
            assert x[i, k] == expected.start
            assert crop(u, w) == expected.start


def test_bad_input():
    f, take, start, w = toy()
    for vals in ([1, 0], [1.5], [], [-8, 10]):
        with pytest.raises(ValueError):
            pointer(vals)
    with pytest.raises(ValueError):
        Text(f.d.token, f.d.ptr + 1)
    for kwargs in ({"j": f.j + 1}, {"i": f.i - 1}, {"ptr": f.ptr + 1}, {"i": f.i[:3]}):
        with pytest.raises(ValueError):
            replace(f, **kwargs)
    for args in [
        (take - 1, start, w),
        (take, start, w * 0),
        (take, start + 1, w),
        (take, start[:3], w),
    ]:
        with pytest.raises(ValueError):
            f.pack(*args)
    with pytest.raises(ValueError):
        placement(f, np.empty((33, 2)))


def teacher(f):
    labels = np.array([[2, 5], [0, 3], [-1, -1], [16, 23], [6, 42]])
    ptr = pointer(np.diff(f.ptr) + [1, 1, 1, -1, -30])
    logits = np.random.default_rng(212).standard_normal((ptr[-1], 2)) * 4
    return Targets.build(ptr, logits, labels, np.array([1, 1, 0, 1, 1])), logits


def test_partition():
    f, take, start, w = toy()
    b = f.pack(take, start, w)
    t, logit = teacher(f)
    soft, hard, ok = t.partition(take, b)
    width = b.ids.shape[1]
    assert soft.shape == (len(take), width + 2, 2)
    np.testing.assert_allclose(soft.sum(1), 1, atol=5e-7)
    for k, i in enumerate(take):
        v = np.exp(logit[t.ptr[i] : t.ptr[i + 1]] / TEMP)
        p = v / v.sum(0)
        expected = np.zeros_like(soft[k])

        def dest(j, k=k):
            if j < 0:
                return 0
            if j < start[k]:
                return width
            if j >= start[k] + b.size[k]:
                return width + 1
            return b.offset[k] + j - start[k]

        for j, s in enumerate(p):
            expected[dest(j - 1)] += s
        np.testing.assert_allclose(expected, soft[k], rtol=3e-6, atol=3e-8)
        np.testing.assert_array_equal(hard[k], [dest(j) for j in t.labels[i]])
        assert ok[k] == t.valid[i]


def test_coarse_refinement():
    f, take, start, w = toy()
    t, _ = teacher(f)
    whole = f.pack(take, np.zeros(len(take), int), 100)
    full = t.partition(take, whole)[0]
    b = f.pack(take, start, w)
    small = t.partition(take, b)[0]
    for i in range(len(take)):
        p = whole.offset[i]
        left, r = start[i], start[i] + b.size[i]
        np.testing.assert_allclose(full[i, p : p + left].sum(0), small[i, -2], atol=2e-7)
        np.testing.assert_allclose(
            full[i, p + r : p + whole.size[i]].sum(0), small[i, -1], atol=2e-7
        )
        np.testing.assert_allclose(full[i, p + left : p + r], small[i, :-2][b.visible[i]])


def test_disjoint_targets():
    from src.outside_set import Study, prepared, supervision

    with pytest.raises(ValueError):
        Study.load(("test",))
    with pytest.raises(ValueError):
        supervision("adv", None, None)
    with pytest.raises(ValueError):
        prepared("unknown")
