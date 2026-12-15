from itertools import product

import numpy as np
import pytest
from scipy import sparse

from src.coincident_reader import FAMILY, METHODS, PositionBook
from src.coincident_text import Words
from src.library_search import MiniBook


@pytest.fixture(scope="module")
def bank():
    rng = np.random.default_rng(413)
    names = [
        "wood",
        "bear",
        "fox",
        "tails",
        "long",
        "speak",
        "river",
        "pick",
        "thick",
        "east",
        "clouds",
        "moon",
        "solar",
        "stone",
        "father",
        "news",
        "late",
        "cat",
        "mouse",
    ]
    docs = [" ".join(rng.choice(names, int(rng.integers(1, 16)))) for _ in range(517)]
    book = MiniBook.build(
        docs,
        {
            "sse": rng.normal(size=(len(docs), 24)).astype("f"),
            "bge": rng.normal(size=(len(docs), 16)).astype("f"),
        },
    )
    p = Words.compile(book, docs)
    h = sparse.random(100, len(docs), density=0.35, format="csr", rng=rng, dtype="f")
    r = PositionBook(book, p, h, np.tile(np.eye(24, dtype="f"), (2, 1, 1)))
    qs = ["the thick wood and bear", "Is there a moon in the sky?", "fox fox", ""]
    q = {
        "sse": rng.normal(size=(len(qs), 24)).astype("f"),
        "raw": rng.normal(size=(len(qs), 16)).astype("f"),
        "gloss": sparse.random(len(qs), 100, density=0.1, rng=rng, dtype="f", format="csr"),
    }
    return book, r, qs, q, h


@pytest.mark.parametrize("key,method", list(product(FAMILY, METHODS)))
def test_shortened_inputs(bank, key, method):
    b, host, qs, q, _ = bank
    x = host.request(qs, q)
    z = x.panel(key)
    y = x.panel(key, method, 128)
    np.testing.assert_array_equal(y.ids, z.ids[:, :128])
    value = z.features(method)
    expected = value.reshape(len(value), len(qs), 512)[:, :, :128].reshape(len(value), -1)
    np.testing.assert_array_equal(y.features(method), expected)
    assert np.isfinite(expected).all()


def test_vanilla(bank):
    b, host, qs, q, h = bank
    fresh = host.request(qs, q)
    score, _ = fresh.channel("gloss")
    np.testing.assert_allclose(score, (q["gloss"] @ h).toarray(), atol=2e-6)
    p = fresh.panel("plain")
    ids, x = host.lookup(qs, q, "static", False)
    np.testing.assert_array_equal(p.ids, ids)
    np.testing.assert_array_equal(p.features("direct").T, x)
    x = host.request(qs, q, fast=True)
    with pytest.raises(ValueError):
        x.panel("invalid")
