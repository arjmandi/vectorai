import numpy as np
import pytest

from experiments.scope_pair_read import other_mean
from src.scope_pair_compact import choose, compact, controls, local, mismatch, statistics
from src.scope_pair_teacher import Layout, Raw, blind, literal, separated
from src.tangent import Memory


def data():
    rng = np.random.default_rng(11630)
    p = np.r_[0, np.cumsum(rng.integers(1, 7, 12))]
    layout = Layout.queries(p)
    q = rng.normal(size=(p[-1], 8))

    def create(ptr):
        k, v = rng.normal(size=(2, ptr[-1], 8))
        return Raw(k, v, np.array(ptr))

    docs = (create([0, 5, 7, 16]), create([0, 2, 6, 13]))
    who = layout.owner(np.array([1, 0, 2]))
    return layout, q, docs, who


def test_reorder():
    layout, q, docs, who = data()
    x = np.arange(len(q))
    expected = np.array([np.mean(x[who == i]) for i in [1, 0, 2]])
    for i, block in enumerate(layout.order):
        word_ids = x[layout.positions[i] : layout.positions[i + 1]]
        assert (who[word_ids] == [1, 0, 2][block // 4]).all()
    assert np.isfinite(expected).all()
    actual = layout.prompts(x[None])
    np.testing.assert_array_equal(actual, other_mean(layout, x[None]))
    orig = layout.index
    assert np.array_equal(np.sort(orig), x)
    a = np.concatenate(
        [x[layout.positions[i] : layout.positions[i + 1]] for i in np.argsort(layout.order)]
    )
    assert np.array_equal(orig[a], x)
    b = layout.totals(x[: layout.plain])
    for i, element in enumerate(b):
        assert element == np.arange(*layout.positions[i : i + 2]).sum()


@pytest.mark.parametrize("factor", [0.0, 1.0, 90.0])
def test_local(factor):
    layout, q, docs, who = data()
    q *= factor
    a = blind(q, layout.plain, docs, 5)
    b = separated(q, layout.plain, docs, who, 7)
    mismatch(a, choose(b))
    literal(q, who, docs, b, layout.plain, range(len(q)))
    iso = local(b)
    scores = statistics(layout, a, iso, iso, a)
    assert np.all(scores[:, :, 6] == 0)
    np.testing.assert_array_equal(scores[:, :, 3], scores[:, :, 9])
    np.testing.assert_allclose(
        scores[:, :, 2] + scores[:, :, 4] - 2 * scores[:, :, 5], scores[:, :, 3], atol=1.0e-10
    )
    if factor == 0.0:
        for i in range(2):
            np.testing.assert_allclose(a.y[0, i, 0], docs[i].v.mean(0))
            np.testing.assert_allclose(a.z[0, i], 0.0, atol=1.0e-13)


def test_tiny_compact():
    layout, q, docs, who = data()
    sizes = [len(d) for d in docs]
    mem = [Memory(d.k, np.zeros(len(d)), d.v) for d in docs]
    out = compact(q, layout.plain, mem, sizes, None)
    mismatch(out, blind(q, layout.plain, docs))
    rand = np.random.default_rng(99)
    biased = [Memory(d.k, rand.normal(size=len(d)), d.v) for d in docs]
    table = np.exp(-np.arange(8193) / 256.0)
    for t in (None, table, table * 0.25, np.ones_like(table)):
        a = compact(q, layout.plain, biased, sizes, t, block=3)
        b = compact(q, layout.plain, biased, sizes, t, block=7, second=True)
        mismatch(a, b)
        if t is not None:
            c = compact(q, layout.plain, biased, sizes, t * 2)
            mismatch(a, c)
    ref = compact(q, layout.plain, biased, sizes, None)
    for i, d in enumerate(biased):
        for j, t in enumerate([1.0, 2.0]):
            w = np.exp(t * (q @ d.k.T) / np.sqrt(8.0) + d.b)
            np.testing.assert_allclose(ref.z[j, i], np.log(w.mean(1)), atol=1.0e-12)
            np.testing.assert_allclose(
                ref.y[j, i], ((w @ d.v) / w.sum(1, keepdims=True))[: layout.plain], atol=1.0e-12
            )
    high = compact(q * 100.0, layout.plain, biased, sizes, table)
    mismatch(high, compact(q * 100.0, layout.plain, biased, sizes, table, second=True))


def test_similarity():
    layout, q, docs, who = data()
    d = [dict(centroid=m.k.mean(0), hidden=m.k) for m in docs]
    x = q[:12]
    result = controls(x, d)
    assert result.shape == (2, 2, 3, 4)
    np.testing.assert_allclose(result, controls(x, d, True), atol=1.0e-15)
    for t, a in enumerate(d):
        top = (
            np.dot(x[1], a["hidden"].T) / np.linalg.norm(x[1]) / np.linalg.norm(a["hidden"], axis=1)
        )
        assert np.isclose(top.max(), result[1, t, 0, 1])
