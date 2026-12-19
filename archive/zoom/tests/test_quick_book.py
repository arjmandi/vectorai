from itertools import product

import numpy as np
import pytest

from src.library_search import MiniBook
from src.quick_book import Compact, extension


@pytest.mark.parametrize("seed,n", list(product(range(9), (7, 238, 240, 1001, 2048, 5000))))
def test_order_ties(seed, n):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(7, n)).astype("f")
    if seed % 3 == 0:
        x = np.round(x, 1)
    if seed % 2:
        x[:, ::3] = -0.0
        x[:, 1::7] = 0.0
    x[0, :] = 0.0
    x[1, :] = 1.0
    x[2, :] = -1.0
    x[3, :4] = [np.float32(1e-40), -np.float32(1e-40), np.float32(1e30), -np.float32(1e30)]
    ids = extension("quick_book").ranks(x)
    goal = np.stack([np.searchsorted(np.sort(-a), -a) for a in x])
    np.testing.assert_array_equal(ids, goal)


@pytest.mark.parametrize(
    "seed,method,context", list(product(range(4), ("terms", "dense", "static"), (True, False)))
)
def test_same_signals_and_fields(seed, method, context):
    rng = np.random.default_rng(seed)
    names = "one key hotel Peter clothes copper clocks crossing neither Yes why".split()
    docs = [" ".join(rng.choice(names, size=rng.integers(2, 20))) for _ in range(681)]
    qs = [
        "When Peter saw copper key",
        "walking faster Peter Neither",
        "why do clocks work",
        "Absent",
    ]
    vec = {
        "sse": rng.normal(size=(681, 32)).astype("f"),
        "bge": rng.normal(size=(681, 48)).astype("f"),
    }
    q = {k: rng.normal(size=(4, v.shape[1])).astype("f") for k, v in vec.items()}
    q["raw"] = -q["bge"]
    book = MiniBook.build(docs, vec)
    rapid = Compact(book)
    ref = book.lookup(qs, q, method, context=context)
    ids, z = rapid.lookup(qs, q, method, context)
    np.testing.assert_array_equal(ids, ref.ids)
    np.testing.assert_allclose(z.reshape(ref.fields.shape), ref.fields, atol=2e-6, rtol=3e-7)
    assert z.flags.f_contiguous


def test_bad():
    v = extension("quick_book")
    with pytest.raises(ValueError):
        v.ranks(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        v.Dictionary(np.array([0, 5]), np.array([3]), np.array([1.0]), 3)
    with pytest.raises(ValueError):
        v.Dictionary(np.array([0, 1]), np.array([-2]), np.array([1.0]), 3)
