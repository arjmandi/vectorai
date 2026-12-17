from dataclasses import dataclass

import numpy as np
import pytest

from src.guten import WORD, Shelf
from src.guten_joint import SPAN, batches, best_starts, dispatch, evaluate


@dataclass
class Fake:
    ids: list
    type_ids: list
    sequence_ids: list
    offsets: list


class Token:
    def no_truncation(self):
        pass

    def no_padding(self):
        pass

    def encode_batch(self, pairs):
        records = []
        for q, d in pairs:
            k = 2 + len(q.split())
            spans = [m.span() for m in WORD.finditer(d)]
            y = [len(m.group()) + 50 for m in WORD.finditer(d)]
            records.append(
                Fake(
                    [1] * k + y + [2],
                    [0] * k + [1] * (len(y) + 1),
                    [None] * k + [1] * len(y) + [None],
                    [(0, 0)] * k + spans + [(0, 0)],
                )
            )
        return records


class Model:
    def __init__(self, name):
        self.name = name
        self.pad = 0
        self.t = Token()

    def predict(self, x, types):
        if self.name == "reader":
            return np.stack([x, x], axis=-1).astype("f")
        return x.max(axis=1).astype("f")


def test_splits():
    shelf = Shelf.build([" ".join(["tile"] * 2300), "one two three"])
    ids = np.array([[0, 1], [1, 0]])
    calls = dispatch(shelf, ["test one", "Q"], ids, True, Token(), 1024)
    for j in range(4):
        rows = [r for r in calls if r.at == j]
        assert all(t.length <= 1024 for t in rows)
        assert np.array_equal(
            np.concatenate([np.arange(t.left, t.right) for t in rows]),
            np.arange(*shelf.ptr[ids.ravel()[j] : ids.ravel()[j] + 2]),
        )
    for cur, x, t in batches(calls, 0, 1024):
        assert len(cur) == len(x) and x.size <= 4096 and x.shape == t.shape
    z, b = evaluate(Model("ettin"), shelf, ["test one", "Q"], ids, "whole")
    assert b["split"] == 2
    assert b["tokens"] <= b["padded"]
    assert z["whole"].tolist() == [[54, 55], [55, 54]]


def test_span():
    shelf = Shelf.build([" One \n two    longer  word", "abcde!", "   z zz  "])
    ids = np.array([[0, 1], [2, 0]])
    z, b = evaluate(Model("reader"), shelf, ["can", "can we"], ids, "reader")
    assert b["calls"] == 4 and b["split"] == 0 and z["other"].shape == (2, 2, 28)
    assert z["raw"].tolist() == [[112, 112], [104, 112]]
    np.testing.assert_array_equal(z["raw"] - z["margin"], 2)
    assert z["coords"][0, 0, :4].tolist() == [2, 3, 14, 20]
    assert z["coords"][1, 0, :4].tolist() == [6, 7, 5, 7]
    assert (z["starts"][:, :, :, 2].sum(-1) > 0.99999).all()


@pytest.mark.parametrize("n", [1, 6, 9, 30, 31, 137])
def test_starts(n):
    v = np.random.default_rng(42).standard_normal((n, 2)) * 20
    # In a very peaked distribution some starts still have small nonzero mass.
    pos = np.arange(n)
    actual = best_starts(v, pos, pos + 1, k=n)
    A = np.zeros((n, n))
    for j in range(n):
        for k in range(j, min(j + SPAN, n)):
            A[j, k] = np.exp((v[j, 0] + v[k, 1]) / 2)
    order = np.argsort(-A.sum(1), kind="stable")
    np.testing.assert_array_equal(actual[:, 0], order)
    np.testing.assert_array_equal(actual[:, 1], A.argmax(1)[order] + 1)
    np.testing.assert_allclose(actual[:, 2], (A.sum(1) / A.sum())[order], atol=1e-8)


def test_overlong_question():
    with pytest.raises(ValueError):
        dispatch(Shelf.build(["w"]), ["word " * 20], np.array([[0]]), True, Token(), 4)
