import numpy as np
import pytest

from src.native import extension
from src.vertex_data import D, N
from src.vertex_support import EMPTY, Index, combine, direct, grouped_sum


def synthetic(n=13):
    rng = np.random.default_rng(864)
    lengths = rng.integers(3, 32, n)
    lengths[0] = 3
    p = np.r_[0, np.cumsum(lengths)]
    ids = rng.integers(1001, 1019, p[-1], dtype="u2")
    ids[p[:-1]] = 101
    ids[p[:-1] + 1] = 2
    ids[p[1:] - 1] = 102
    # Dyadic examples let us check exact agreement and force some ties.
    q = rng.integers(-2, 3, (11, N, D)).astype("f") / 8
    q[2] = 0
    x = rng.integers(-2, 3, (p[-1], D)).astype("f") / 8
    a = rng.integers(-1, 2, D).astype("f") / 8
    return q, x, p, ids, a


def brute(q, x, p):
    z = q.reshape(-1, D).astype(float)
    y = []
    s = []
    for i, j in zip(p[:-1], p[1:], strict=True):
        values = z @ x[i:j].T
        y.append(values.max(1).reshape(len(q), N).mean(1))
        s.append(x[i:j][values.argmax(1)].mean(axis=0, dtype=float))
    return np.array(y).T, np.vstack(s)


@pytest.mark.parametrize("batch", [1, 5, 11])
@pytest.mark.parametrize("gradient", [False, True])
def test_direct(batch, gradient):
    q, x, p, _, _ = synthetic()
    y, s = brute(q, x, p)
    f = direct(q, x.astype("e"), p, gradient, batch, group_block=3)
    np.testing.assert_array_equal(f.value, y)
    if gradient:
        np.testing.assert_array_equal(f.slope, s)
    else:
        assert f.slope is None
    assert f.probes == len(q) * N * len(x)


def test_group_origins():
    _, x, p, ids, _ = synthetic()
    u = combine(x, p, ids)
    assert np.all(np.diff(u.rate) <= 0)
    assert u.rate.sum() == len(ids) - 3 * len(u.marker)
    for g, (i, j) in enumerate(zip(p[:-1], p[1:], strict=True)):
        np.testing.assert_array_equal(u.anchor[g], (x[i] + x[j - 1]) / 2)
        np.testing.assert_array_equal(u.marker[g], x[i + 1] - u.anchor[g])
        use = u.groups == g
        local = ids[i + 2 : j - 1]
        assert list(sorted(u.codes[u.slots[use]])) == list(np.unique(local))
        for t, w in zip(u.slots[use], u.individual[use], strict=True):
            sel = local == u.codes[t]
            np.testing.assert_allclose(w, (x[i + 2 : j - 1][sel] - u.anchor[g]).mean(0))


@pytest.mark.parametrize("marker", [False, True])
@pytest.mark.parametrize("displaced", [False, True])
@pytest.mark.parametrize("batch", [1, 6])
def test_sparse_support_and_faces(marker, displaced, batch):
    q, x, p, ids, e = synthetic()
    u = combine(x, p, ids)
    # Construct exact binary scores even with a per-incidence offset.
    c = x[: len(u.codes)]
    bump = (np.arange(len(u.groups)) % 5 - 2).astype("f") / 4
    idx = Index(
        len(u.marker),
        c,
        u.groups,
        u.slots,
        e,
        bump if displaced else None,
        u.marker if marker else None,
    )
    bag = []
    for g in range(len(u.marker)):
        bag.append([np.zeros(D, np.float32)])
        if marker:
            bag[-1].append(u.marker[g])
        for j in np.flatnonzero(u.groups == g):
            bag[-1].append(c[u.slots[j]] + (bump[j] * e if displaced else 0))
    y, s = brute(
        q, np.vstack([np.vstack(i) for i in bag]), np.r_[0, np.cumsum(list(map(len, bag)))]
    )
    f = idx.apply(q, True, batch)
    np.testing.assert_array_equal(f.value, y)
    np.testing.assert_array_equal(f.slope, s)
    a = idx.apply(q, False, batch)
    np.testing.assert_array_equal(f.value, a.value)
    assert a.slope is None
    assert a.probes == f.probes < len(q) * N * len(u.groups)
    assert a.opened == f.opened < len(q) * N * len(c)
    for eps in (0.01, 0.1, 0.25, 1, 4):
        alt = idx.apply(q, False, batch, floor=eps)
        assert np.all(0 <= f.value - alt.value)
        assert np.max(f.value - alt.value) <= eps
        assert alt.probes <= f.probes


def test_bad_keys_and_empty_selection():
    q, x, p, ids, e = synthetic()
    u = combine(x, p, ids)
    assert grouped_sum(np.array([], "i"), np.empty((0, D)), 10).shape == (10, D)
    zero = np.zeros_like(u.vectors)
    f = Index(len(u.anchor), zero, u.groups, u.slots).apply(q)
    assert f.opened == f.probes == 0
    assert not f.value.any() and not f.slope.any()
    with pytest.raises(ValueError):
        Index(1, zero, u.groups, u.slots)
    with pytest.raises(ValueError):
        Index(len(u.anchor), zero, u.groups, u.slots, e, np.array([0]))
    with pytest.raises(ValueError):
        direct(q.astype("e"), x, p)
    with pytest.raises(ValueError):
        direct(q, x[:-2], p)
    ids[0] = 7
    with pytest.raises(ValueError):
        combine(x, p, ids)
    mod = extension("vertices")
    with pytest.raises(ValueError):
        mod.dense(np.zeros((N, 5), "f"), np.array([0, 3, 2, 5], "i"), True)
    with pytest.raises(ValueError):
        mod.Reader(2, np.array([0, 8, 1], "i"), np.array([0], "i"), EMPTY)
    with pytest.raises(ValueError):
        mod.Reader(2, np.array([0, 1], "i"), np.array([-1], "i"), EMPTY)
