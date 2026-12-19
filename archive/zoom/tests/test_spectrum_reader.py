from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from src.coincident_text import encode
from src.library_search import CHANNELS, MiniBook
from src.native import extension
from src.spectrum_reader import (
    DEPTH,
    FAMILIES,
    PLAIN,
    ZERO,
    Book,
    coded,
    compile_postings,
    postings,
    top,
)


class Table:
    def __init__(self, name):
        self.name = name
        self.t = self
        self.unk = None
        self.vocab = 123
        self.query = np.ones(self.vocab, "f")
        self.config = {"max_length": 4}
        self.weights = np.random.default_rng(42).standard_normal((self.vocab, 17), dtype="f")
        self.layers = {"dyt.beta": 1, "dyt.bias": 0, "dyt.alpha": 1}

    def encode(self, x, add_special_tokens=False):
        if isinstance(x, str):
            return SimpleNamespace(ids=[ord(t) % self.vocab for t in x])
        if self.name == "shimmer":
            r = np.zeros((len(x), self.vocab), "f")
            for j, s in enumerate(x):
                for i in self.encode(s).ids:
                    r[j, i] += 1
            return sparse.csr_matrix(r)
        return np.array([self.weights[self.encode(s).ids].mean(0) for s in x])


def docs(m):
    return [
        ("🍐 Zéro, caT %d " % (i % 37)) * (1 + i % 3)
        + ("act five or " if i % 7 else "five ")
        + ("Then down stairs" if i % 5 else "the fifth captain")
        for i in range(m)
    ]


@pytest.mark.parametrize("m", [128, 129, 181, 512, 2029])
@pytest.mark.parametrize(
    "query",
    [
        "",
        "not a match",
        "a In there and the fifth",
        "act act five",
        "CAts and Zéro, five or later?",
    ],
)
def test_nominations(m, query):
    base = MiniBook.build(docs(m), {})
    native = compile_postings(base)
    a, b, c, q = coded(query, base.vocab)
    ids, x = native.rank(a, b, c, *ZERO, q)
    ref = base.signals([query], {}, "terms")
    scores = [r[0].astype("d") for r in ref.values()]
    norms = [(r - r.mean()) / max(1e-6, r.std()) for r in scores]
    f = 4 * (norms[0] + norms[1] + norms[2] + 0.35 * norms[6]) / 3
    g = f.astype("f").astype("d")
    # Ties may reflect different sparse contraction orders in the reference implementation.
    np.testing.assert_allclose(np.sort(g)[::-1][:DEPTH], x[-8], rtol=2e-6, atol=2e-6)
    assert np.all(np.diff(x[-8]) <= 0) and np.all(np.diff(ids)[np.diff(x[-8]) == 0] > 0)
    np.testing.assert_array_equal(x[0], base.words[ids])
    np.testing.assert_allclose(x[1], base.words[ids] / base.words.mean(), rtol=1e-6)
    np.testing.assert_array_equal(x[-4:], np.broadcast_to(q[:, None], (4, DEPTH)))
    for i, (r, z) in enumerate(zip(scores, norms, strict=True)):
        y = x[4 + 4 * i : 8 + 4 * i]
        np.testing.assert_allclose(y[0], r[ids], rtol=2e-6, atol=1e-6)
        np.testing.assert_allclose(y[1], z[ids], rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(y[2], z[ids] - z[ids].max(), rtol=2e-6, atol=2e-6)
        np.testing.assert_array_equal(y[3], (y[0] > y[0][:, None]).sum(1))
    np.testing.assert_array_equal(b, encode([query], base.vocab[1])[1])
    if not query:
        np.testing.assert_array_equal(ids, np.arange(DEPTH))


@pytest.mark.parametrize(
    "query", ["", "act down stairs", "three and four And the fifth", "🍐 Zéro, caT"]
)
def test_train_live_and_selective_parity(query):
    b, meta = Book.write(docs(163), {k: Table(k) for k in ("sse", "shimmer")})
    assert meta["paragraphs"] == 163 and meta["expanded_bytes"] > meta["plain_bytes"]
    assert meta["field_bytes"] == b.field.bytes
    t = b.inputs(query)
    for k in FAMILIES:
        p = b.request(query, k in PLAIN)
        ids, x = t[k]
        np.testing.assert_array_equal(ids, p.ids)
        np.testing.assert_array_equal(b.design(k, query, p, None), x)
        for v in (1, 12, 25, 128):
            keys = np.random.default_rng(v).permutation(128)[:v]
            np.testing.assert_array_equal(b.design(k, query, p, keys), x[:, keys])
    p = b.request(query)
    np.testing.assert_allclose(
        b.design("scan", query, p, None), t["scale"][1], rtol=2e-5, atol=2e-5
    )


def test_native_invalid():
    ext = extension("spectrum")
    base = MiniBook.build(docs(129), {})
    inputs = [postings(base.saved[k]) for k in CHANNELS]
    engine = ext.Nominations(base.words, inputs)
    a, b, c, q = coded("happy", base.vocab)
    for row in (inputs[:6], inputs * 2, [(np.array([0], "i"), a, a.astype("f")), *inputs[1:]]):
        with pytest.raises(ValueError):
            ext.Nominations(base.words, row)
    for row in (np.array([-2], "i"), np.array([2**20], "i"), np.zeros((2, 2), "i")):
        with pytest.raises(ValueError):
            engine.rank(row, b, c, *ZERO, q)
    with pytest.raises(ValueError):
        engine.rank(a, b, c, a, a.astype("f"), q)
    with pytest.raises(ValueError):
        engine.rank(a, b, c, *ZERO, np.ones(5, "f"))
    np.testing.assert_array_equal(top(np.array([2, 4, 0]), np.array([0.0, 1.0, 1.0]), 2), [0, 4])
