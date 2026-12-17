import json

import numpy as np
import pytest

from experiments.sparse_write import check_counts, compare, prepare


class Encoder:
    def __init__(self):
        self.items = []

    def ids(self, texts):
        self.items.extend(texts)
        return [[10] * len(t.split()) for t in texts]

    def __call__(self, x, types):
        return np.ones((len(x), 1, 384), "f")


def test_book_only():
    e = Encoder()
    book = ["x " * 550 + "y", "two words"]
    v, d = prepare(e, book)
    assert e.items[:2] == book and set(v) == {"passage", "child"}
    assert v["passage"].shape == (2, 384) and v["child"].shape == (7, 384)
    assert d["passage_chunks"] == 3 and d["passage_pieces"] == 559
    assert compare(v["passage"], v["passage"])["max_cosine"] == 0
    check_counts(d, d)
    with pytest.raises(ValueError):
        check_counts(d, d | {"child_padded": 0})


def test_vectors():
    a = np.eye(2, dtype="f2")
    z = compare(a, a[::-1])
    assert json.loads(json.dumps(z)) == z
    assert z["cosine"] == 2 and z["changed"] == 4 and z["rows_changed"] == 2
    for bad in (a / 2, a[:1], a.astype("f"), a * np.nan):
        with pytest.raises(ValueError):
            compare(a, bad)
