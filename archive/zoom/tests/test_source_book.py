from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.atlas import Atlas
from src.catalog import Catalog, compile_index, pack
from src.source_book import fixed, vectors
from src.story_compile import Compiler


@pytest.mark.parametrize("seed", range(30))
def test_dense_equilibrium(seed):
    rng = np.random.default_rng(seed)
    n = seed + 1
    x = rng.random((n, seed % 9))
    x[x < 0.6] = 0
    g = (np.arange(n) // 5).astype(int)
    b = rng.normal(size=n)
    alpha = [0, 0.5, 0.72, 0.81][seed % 4]
    inv = np.divide(1, x.sum(0), out=np.zeros(x.shape[1]), where=x.sum(0) > 0)
    a = (x * inv) @ x.T + np.eye(n)
    v = np.diag((g[:-1] == g[1:]).astype(float), k=1)
    a += v + v.T
    z = a / a.sum(1, keepdims=True)
    truth = np.linalg.solve(np.eye(n) - alpha * z, (1 - alpha) * b)
    for tolerance in (1e-3, 1e-6, 1e-8):
        out, limit, steps = fixed(csr_matrix(x), g, b, alpha, tolerance)
        assert np.max(np.abs(out - truth)) <= limit + 3e-13
        assert limit <= tolerance and 1 <= steps <= 128


def test_bad_inputs():
    w = vectors(["December", "October"])
    with pytest.raises(ValueError):
        fixed(w, [0], [1])
    with pytest.raises(ArithmeticError):
        fixed(w, [0, 0], [1, 0], iterations=1)
    with pytest.raises(ValueError):
        fixed(-w, [0, 0], [1, 1])
    with pytest.raises(ValueError):
        fixed(w, [0, 0], [1, 1], alpha=1)


@pytest.mark.parametrize("promise", [True, False])
def test_read_write(promise):
    a = " \r\n\r\nWinds carried the library map away.\n\nNo book was harmed."
    b = "\r\n Mira put a note on a window. Later, Mira found her bicycle outside.\n"
    text = a + b
    split = len(a.split())
    n = len(text.split())
    record = {}
    with patch("src.story_compile.CatBoostRegressor", side_effect=AssertionError):
        compiler = Compiler("source", promise=promise)
        book = compiler.encode(text, [(0, split, "Library"), (split, n, "Bicycle")], audit=record)
        assert compiler.bytes == 0
    assert record["last_bound"] <= 1e-6
    assert book.recipe.startswith("story-1/source")
    assert Atlas.unpack(book.pack()).text == text
    assert book.open(n)["excerpts"][0]["text"] == text
    state = compile_index(book)
    with pytest.raises(ValueError):
        compile_index(book, model=lambda _: None)
    lookup = Catalog.decode(book, pack(state))
    assert lookup.search("bicycle")[0]["chapter"] == 2
    assert lookup.search("library")[0]["chapter"] == 1
    assert lookup.search("mismatch") == []
    plan = lookup.plan("bicycle")
    for cap in [1, 8, 24, 50]:
        r = plan.open(cap)
        assert r["words"] <= cap
        if r["words"]:
            assert r["text"] == text[r["start"] : r["end"]]


@pytest.mark.parametrize("s", [" 📚 \r\n", "a", "هذا نص.", "of. and.", "Over."])
def test_ngram_empty(s):
    b = Compiler("source").encode(s)
    assert b.text == Atlas.unpack(b.pack()).text
    assert np.isfinite(b.rates).all()
