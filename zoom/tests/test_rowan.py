from itertools import product

import numpy as np
import pytest

from src.rowan import (
    LEVELS,
    METHODS,
    Input,
    channels,
    magnitude,
    normalize,
    response,
    retain,
    scores,
)
from src.rowan_data import Source, Stream


def pairs():
    return [([8, 3, 7], [200 + i for i in range(37)]), ([19], [25, 9, 175]), ([1, 4], [12])]


def test_positions_and_clipping():
    x = Input.make([*pairs(), ([1, 2], np.arange(1, 501))])
    assert x.ids.shape == (4, 384)
    assert x.bill.tolist() == [43, 7, 6, 384]
    assert x.length.tolist() == [37, 3, 1, 379]
    for i, (q, d) in enumerate(pairs()):
        np.testing.assert_array_equal(x.ids[i, x.doc[i]], d)
        assert np.all(x.types[i, x.doc[i]] == 1)
        assert x.ids[i, x.bill[i] - 1] == 102
        np.testing.assert_array_equal(x.ids[i, 1 : 1 + len(q)], q)
    keep = retain(x.ids.astype(float), x.doc, 0.25)
    ind, mask = x.rows(keep)
    for i in range(4):
        target = np.flatnonzero(x.valid[i] & (~x.doc[i] | keep[i]))
        np.testing.assert_array_equal(ind[i, mask[i]], target)
        assert (ind[i, ~mask[i]] == 0).all()


@pytest.mark.parametrize("seed", range(19))
def test_positions_with_gaps(seed):
    x = Input.make(pairs())
    rng = np.random.default_rng(seed)
    y = rng.normal(size=(*x.ids.shape, 2)).astype("f")
    r = retain(rng.random(x.ids.shape), x.doc, 0.25)
    result = x.choose(y, r)
    for i in range(3):
        at = np.flatnonzero(r[i])
        candidates = [(a, b) for a, b in product(at, at) if 0 <= b - a < 30]
        a, b = max(candidates, key=lambda pair: y[i, pair[0], 0] + y[i, pair[1], 1])
        np.testing.assert_array_equal(result[i, 1:3], [a - x.begin[i], b - x.begin[i] + 1])
    assert x.surviving(r, result).all()


def test_never_compact_over_length_limit():
    x = Input.make(pairs())
    y = np.zeros((*x.ids.shape, 2))
    loc = x.begin[0]
    y[0, loc, 0] = 8
    y[0, loc + 35, 1] = 7
    mask = x.doc.copy()
    mask[0, loc + 1 : loc + 35] = False
    a = x.choose(y, mask)
    np.testing.assert_array_equal(a[0, 1:3], [0, 1])


@pytest.mark.parametrize("seed", range(11))
def test_response(seed):
    rng = np.random.default_rng(seed)
    x = Input.make(pairs())
    y = rng.normal(size=(*x.ids.shape, 2))
    e, d = response(y, x.doc)
    np.testing.assert_allclose(d.sum(1), 1)
    assert not d[~x.doc].any()
    offset = y.copy()
    offset[x.doc] += 4.0
    np.testing.assert_allclose(response(offset, x.doc)[0], e + 8)
    offset[:, 0] += 2.0
    np.testing.assert_allclose(response(offset, x.doc)[0], e + 6)
    u = rng.normal(size=x.ids.shape) * x.doc
    h = 1e-5
    fd = (response(y + h * u[:, :, None], x.doc)[0] - response(y - h * u[:, :, None], x.doc)[0]) / (
        2 * h
    )
    np.testing.assert_allclose(fd, 2 * (u * d).sum(1), atol=1.0e-8)


@pytest.mark.parametrize("seed", range(7))
def test_context_gates(seed):
    x = Input.make(pairs())
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(len(x.ids), 12, x.ids.shape[1]))
    a = rng.random(x.ids.shape)
    channel = channels(g, a, x.doc)
    np.testing.assert_allclose(channel.sum(1), 1)
    np.testing.assert_array_equal(channel[~x.doc], 0)
    y = rng.normal(size=(*x.ids.shape, 2))
    s = scores(x, y, channel, rng.random(x.ids.shape))
    assert tuple(s) == METHODS
    for v in s.values():
        previous = np.zeros_like(x.doc)
        for level in (*LEVELS, 1.0):
            keep = retain(v, x.doc, level)
            assert not (previous & ~keep).any()
            np.testing.assert_array_equal(keep.sum(1), np.ceil(level * x.length))
            previous = keep
        np.testing.assert_array_equal(previous, x.doc)


def test_quadratic_response():
    g = np.array([[[1.0, 1.0], [-1.0, 2.0]]])
    rng = np.array(list(product([-1.0, 1.0], repeat=3)))
    change = (rng[:, [0]] + rng[:, 1:]) @ g[0]
    np.testing.assert_allclose(magnitude(g)[0] ** 2, (change**2).mean(0))
    doc = np.array([[False, True, True]])
    np.testing.assert_allclose(normalize(np.zeros((1, 3)), doc), [[0.0, 0.5, 0.5]])


@pytest.mark.parametrize("pairs", [[], [([], [1])], [([1], [])], [([1] * 381, [2])], [([0], [1])]])
def test_bad_input(pairs):
    with pytest.raises(ValueError):
        Input.make(pairs)


def test_invalid_scope():
    x = Input.make(pairs())
    with pytest.raises(ValueError):
        x.rows(np.zeros_like(x.valid))
    with pytest.raises(ValueError):
        retain(x.ids, x.doc, 0.0)
    with pytest.raises(ValueError):
        Source.make("test")
    with pytest.raises(ValueError):
        Stream.load("adv", "doc")


def test_original_column_order():
    p = pairs()

    def stream(group):
        v = np.concatenate(group)
        return Stream(v, np.r_[0, np.cumsum(list(map(len, group)))], np.zeros((len(v), 2), int))

    q, d = zip(*p, strict=True)
    pack = Input.make(p)
    v = Source(
        "pilot",
        stream(q),
        stream(d),
        np.arange(len(q)),
        np.arange(len(d)),
        np.zeros(len(q)),
        pack.bill,
        np.r_[0, np.cumsum(pack.length + 1)],
        None,
    )
    order = np.array([1, 2, 0])
    x = v.batch(order)
    loc, ix = v.index(order, x)
    result = np.zeros(v.ptr[-1], int)
    result[ix] = x.ids[loc]
    np.testing.assert_array_equal(result, np.concatenate([[101, *row] for row in d]))
    assert sorted(np.concatenate(list(v.order(1)))) == [0, 1, 2]
