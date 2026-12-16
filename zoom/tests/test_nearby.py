from dataclasses import replace

import numpy as np
import pytest

from experiments.nearby_data import shrink
from src.native import extension
from src.nearby import BASE, KINDS, SCALES, WIDTH, Streams, recurrence


def sample(seed, n=6):
    rng = np.random.default_rng(seed + 3456)
    alphabet = np.asarray([100, 1010, 1037, 1038, 1440, 1999, 2130, 2440, 4100, 7711, 15000, 65535])
    q = np.r_[0, np.cumsum(rng.integers(1, 28, n))]
    d = np.r_[0, np.cumsum(rng.integers(1, 385, 12))]
    query = rng.choice(alphabet, q[-1])
    doc = rng.choice(alphabet, d[-1])
    query[: q[1]] = 100
    ids = np.argsort(rng.random((n, 12)), axis=1)[:, :8]
    lengths = np.diff(d)[ids]
    a = rng.integers(0, lengths)
    b = rng.integers(a + 1, lengths + 1)
    a[0] = 0
    b[0] = lengths[0]
    x = Streams(query, q, doc, d, ids)
    head = np.stack((a, b), 2).astype(float)
    y = dict(
        question=np.diff(q),
        lead=query[q[:-1]],
        initial=doc[d[ids] + a],
        last=doc[d[ids] + b - 1],
        head=head,
        lengths=lengths,
        starts=a,
        ends=b,
    )
    return x.verify(y), y


@pytest.mark.parametrize("seed", range(16))
@pytest.mark.parametrize("view", KINDS)
def test_independent(seed, view):
    x, y = sample(seed)
    actual = extension("nearby").features(
        x.question, x.qp, x.document, x.dp, x.addresses, y["head"].astype("i"), KINDS.index(view)
    )
    expect = []
    for i, ids in enumerate(x.addresses):
        q = x.question[slice(*x.qp[i : i + 2])]
        docs = [x.document[slice(*x.dp[j : j + 2])] for j in ids]
        freq = {k: sum(k in d for d in docs) for k in q}
        expect.append(
            [recurrence(q, d, y["head"][i, j].astype(int), freq, view) for j, d in enumerate(docs)]
        )
    np.testing.assert_allclose(actual, expect, rtol=2e-14, atol=2e-14)
    v = x.features(y, view)
    np.testing.assert_array_equal(actual.astype("f"), v)
    np.testing.assert_array_equal(v[:, :, :BASE], x.features(y, "bag"))
    if view != "bag":
        assert v.shape[2] == WIDTH
        z = v[:, :, BASE:].reshape(*v.shape[:2], 3, 6)
        np.testing.assert_allclose(z[:, :, :, :2].sum(-1), z[:, :, :, 2:4].sum(-1), atol=2e-7)
        assert np.all(np.diff(z, axis=2) >= 0)
        assert np.all(z[:, :, :, 5] <= z[:, :, :, 2])


@pytest.mark.parametrize("left", [1, 4, 5, 16, 17, 64, 65, 191])
def test_edges(left):
    q = np.array([1038])
    doc = np.full(384, 100)
    doc[191 - left] = 1038
    doc[191 + left] = 1038
    for kind in KINDS[1:]:
        z = recurrence(q, doc, (191, 192), {1038: 1}, kind)[BASE:].reshape(3, 6)
        for k, r in enumerate(SCALES):
            expected = float(left <= r) if kind == "window" else np.exp(-left / r)
            np.testing.assert_allclose(z[k], expected, atol=2e-14)
    doc[191] = 1038
    z = recurrence(q, doc, (191, 192), {1038: 1}, "field")[BASE:].reshape(3, 6)
    assert not z[:, 5].any() and z[:, :5].min() > 0


def test_validation():
    x, y = sample(881)
    q, p = shrink(x.question, x.qp, np.array([4, 1, 1]))
    for k, i in enumerate((4, 1, 1)):
        np.testing.assert_array_equal(q[slice(*p[k : k + 2])], x.question[slice(*x.qp[i : i + 2])])
    with pytest.raises(ValueError):
        replace(x, qp=x.qp[::-1]).verify(y)
    with pytest.raises(ValueError):
        replace(x, addresses=np.zeros_like(x.addresses)).verify(y)
    with pytest.raises(ValueError):
        x.verify({**y, "initial": y["initial"] + 1})
    with pytest.raises(ValueError):
        x.features({**y, "head": np.zeros_like(y["head"])}, "field")
    with pytest.raises(ValueError):
        replace(x, addresses=x.addresses + 50).features(y, "window")
    with pytest.raises(ValueError):
        replace(x, document=x.document - 65536).features(y, "field")
    with pytest.raises(ValueError):
        replace(x, question=x.question + 65536).features(y, "field")
    with pytest.raises(ValueError):
        x.features(y, "answer")
