from itertools import product

import numpy as np
import pytest

from src.index import BM
from src.library_dp import SCALE
from src.library_policy import search
from src.library_search import METHODS, MiniBook, neighborhood, order


@pytest.mark.parametrize("method,context", list(product(METHODS, [False, True])))
def test_reopened(tmp_path, method, context):
    docs = [
        "What is a tiger?",
        "The sea",
        "Joe lives in the mountains.",
        "The sun was shining.",
        "London UK",
        "…",
    ]
    queries = ["is a lion a tiger?", "The sea, the same old sea", "WHO?", "UK in London", ""]
    rng = np.random.default_rng(1)
    bank = {k: rng.normal(size=(len(docs), 24)).astype("f") for k in ("bge", "sse")}
    q = {k: rng.normal(size=(len(queries), 24)).astype("f") for k in ("bge", "sse", "raw")}
    index = MiniBook.build(docs, bank)
    index.save(tmp_path / "bank.npz")
    restored = MiniBook.load(tmp_path / "bank.npz", method)
    A = index.lookup(queries, q, method, len(docs), context)
    np.testing.assert_allclose(
        index.signals(queries, q, method)["bm"], BM(docs).score(queries), rtol=2e-6
    )
    for r, s in enumerate(queries):
        B = restored.lookup(
            [s], {k: v[r : r + 1] for k, v in q.items()}, method, len(docs), context
        )
        assert B.names == A.names
        np.testing.assert_array_equal(A.ids[r], B.ids[0])
        np.testing.assert_allclose(A.fields[r], B.fields[0], rtol=1.0e-6, atol=1.0e-6)
        assert len(set(A.names)) == len(A.names) == A.fields.shape[2]


@pytest.mark.parametrize("k", [1, 2, 16, 128, 512, 1952])
def test_ordered(k):
    rng = np.random.default_rng(k)
    x = rng.integers(10, size=(9, 1952)).astype("f")
    x[0] = 0
    np.testing.assert_array_equal(order(x, k), np.argsort(-x, axis=1, kind="stable")[:, :k])


@pytest.mark.parametrize("rate", [0.01, 1.0, 16.0, 64.0, 1.0e4])
def test_neighbor(rate):
    x = np.arange(100).reshape(5, -1).astype("d") / 100
    a, b = neighborhood(x, rate)
    h = np.exp(-1 / rate)
    n = x.shape[1]
    k = np.arange(n)
    m = np.where(
        k[:, None] > k[None, :], (1 - h) * h ** np.maximum(0, (k[:, None] - k[None, :] - 1)), 0.0
    )
    np.testing.assert_allclose(a, x @ m.T)
    np.testing.assert_allclose(b, x @ m)


@pytest.mark.parametrize("seed", range(60))
def test_late_open(seed):
    rng = np.random.default_rng(seed)
    n, b, m = 9, 6, 14
    prior = rng.dirichlet(np.ones(4) * 0.45, size=n)
    prob = rng.dirichlet(np.ones(b) * 0.02, size=n)
    if seed % 10 == 0:
        prob[:] = 1 / b
    raw = rng.normal(size=(n, b, m))
    ids = np.argsort(-raw, axis=2, kind="stable")
    x = -np.sort(-raw, axis=2)
    size = np.full(b, m, dtype="i")

    def available(j, idx):
        return ids[idx, j] + j * m, x[idx, j]

    levels = (1, 3, 7, 9)
    alpha = 1 + 0.1 * (seed % 4)
    blend = (seed % 3) / 2
    exact = search(prob, prior, size, available, alpha, blend, levels, b)
    last = None
    for style in ("sum", "step", "count"):
        paid = np.zeros((n, b), int)

        def one(j, idx, paid=paid):
            paid[idx, j] += 1
            return available(j, idx)

        actual = search(prob, prior, size, one, alpha, blend, levels, style)
        np.testing.assert_array_equal(actual.touched, paid)
        np.testing.assert_array_equal(actual.opened * m, actual.work)
        np.testing.assert_array_equal(actual.utility, exact.utility)
        for k in levels:
            assert np.array_equal(actual.views[k], exact.views[k])
        if last is not None:
            assert np.all(last >= actual.opened)
        last = actual.opened
    for step in (1, 3):
        cheaper = search(prob, prior, size, available, alpha, blend, levels, "count", 0.02, step)
        assert np.all(cheaper.upper >= exact.utility)
        assert np.all(exact.utility - cheaper.utility <= 0.02 * SCALE)
        if step == 1:
            assert np.all(cheaper.opened <= last)


def test_reject():
    p = np.ones((2, 1))
    with pytest.raises(ValueError):
        search(p, p, [8], None, 1.0, 0.5, levels=(1, 1))
    with pytest.raises(ValueError):
        search(p, p, [8], None, 1.0, 0.5, levels=(1,), policy=2)
