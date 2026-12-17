import numpy as np
import pytest

from experiments.guten_data import COUNTS, Book
from experiments.guten_marks import Mark
from experiments.guten_retrieval import METHODS, K, evaluate, summarize


def base(n):
    book = Book(["lake", "Wide RED lake", "red", "BLUE", "sea"] + ["other"] * 15, ["q"] * n)
    ids = np.broadcast_to(np.arange(20), (n, len(METHODS), 20)).copy()
    return book, ids


def test_first_only():
    b, z = base(3)
    a, info = evaluate(b, [Mark("red", 2), Mark("lake", 0), Mark("missing", -1)], z)
    assert info["absent"] == 1 and info["annotated"] == 2 and info["invalid"] == 1
    assert info["repeated"] == 2
    assert a[0]["hits"] == 1 and a[1]["hits"] == 2 and a[1]["original"] == 1
    assert a[1]["discount"] == pytest.approx(1 + 1 / np.log2(3))
    assert a[1]["penalty"] == pytest.approx(1 + 1 / 3)
    assert a[1]["words"] == 12
    assert a[-1]["discount"] == a[1]["discount"]


def test_replay():
    b, z = base(30)
    z[:, METHODS.index("all")] = np.roll(z[:, METHODS.index("all")], -1, axis=1)
    data, _ = evaluate(b, [Mark("red", 2)] * 30, z)
    rows = [dict(book=str(i), split=s, questions=30) for i, s in enumerate(COUNTS)]
    inputs = [dict(**m, **v) for m in rows for v in data]
    summary, delta = summarize(rows, inputs)
    assert len(summary) == 4 * len(METHODS) * len(K)
    assert delta[0]["hit"] == delta[0]["hit_low"] == 1
    assert delta[1]["hit"] == delta[1]["hit_high"] == 0
    inputs[-1]["discount"] = 80
    with pytest.raises(ValueError):
        summarize(rows, inputs)
