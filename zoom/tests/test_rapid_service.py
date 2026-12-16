from types import SimpleNamespace

import numpy as np
import pytest

from src.rapid import ENCODERS, MAX, Book, Prepared
from src.rapid_service import BM, DIMS, NAMES, OPTIONS, PRIMARY, Reader, issue


def test_order():
    n = len(OPTIONS)
    assert len(set(NAMES)) == n == 45
    a = list(issue(17, 7, 2))
    assert len(a) == 2 * n * 7
    assert {tuple(row[:3]) for row in a} == {
        (k, i, j) for k in range(2) for i in range(7) for j in range(n)
    }
    for row, opposite in zip(a, reversed(a), strict=True):
        assert row[0] != opposite[0] and row[1:3] == opposite[1:3]
        assert row[3] + opposite[3] == n - 1


class Mock:
    def predict(self, x, thread_count, prediction_type):
        assert thread_count == 1 and prediction_type == "RawFormulaVal"
        return -abs(np.arange(len(x), dtype=float) - 9.0)


def test_service():
    rng = np.random.default_rng(411)
    z = np.full((1, 32), 103, "<u2")
    z[0, :5] = [101, 1, 18, 19, 102]
    d = [[101, 2, 18, 20, 102]] * MAX
    docs = [f"Source {i} and {i * i}" for i in range(MAX)]
    p = np.arange(MAX + 1) * 5
    book = Book(docs, np.array(d, "<u2").ravel(), p, [13])
    vectors = rng.normal(size=(5 * MAX, 96)).astype("f")
    q = rng.normal(size=(1, 32, 96)).astype("f")
    q /= np.linalg.norm(q, axis=2, keepdims=True)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    op = Prepared(vectors, p)
    a = Reader(
        SimpleNamespace(single=lambda text: z),
        {k: lambda x: q for k in ENCODERS},
        {(plan.mode, plan.layer): Mock() for plan in OPTIONS},
        book,
        {k: op for k in ENCODERS},
    )
    response = {}
    for plan in OPTIONS:
        out = a.reply("Source 2 and 4", plan)
        out.audit(docs)
        assert len(DIMS) == len(out.elapsed) + len(out.charges) + 1
        response[plan] = out
    assert response[BM].charges[:2] == (0, 0)
    assert response[PRIMARY].charges[:2] == (128, 640)
    assert book.bytes() > 0
    with pytest.raises(ValueError):
        response[PRIMARY].audit([""] * MAX)
