from collections import Counter
from hashlib import sha256
from itertools import product

import numpy as np
import pytest

from experiments.absence_overlap import ceiling, weighted
from src.absence import Example, Request, flags, measure
from src.absence_work import Fixed, distinct, fingerprint, identifier


def row(k, y="", prop="birth"):
    return Example(prop, "Where is XXX?", k, "A phrase", (y,) if y else ())


def test_non_ascii_literal():
    req = Request("Günter", "hi", "who")
    assert identifier(req) == sha256('["Günter","hi","who"]'.encode()).digest()
    assert identifier(Fixed("Günter", "hi", "who")) == identifier(req)


def test_dedup_without_answers():
    a = [row("k", "x"), row("y"), row("k", "x", "death"), row("k", "z")]
    ids, asks = distinct(a, 2)
    assert set(ids) == {0, 1}
    assert sorted(identifier(t) for t in asks) == list(map(identifier, asks))
    i, j = distinct(a, 3, True)
    assert set(i) == {0, 1, 2}
    assert len(set(q.property for q in j)) == 2
    assert fingerprint(asks) == fingerprint(distinct(a[::-1], 2)[1])
    for n in (0, 3, 5):
        with pytest.raises(ValueError):
            distinct(a, n)
    w = weighted(a)
    assert np.isclose(w["each"].sum(), 2.0)
    assert np.array_equal(w["first"], [True, True, False, False])


@pytest.mark.parametrize("seed", range(80))
def test_best_equal_answers(seed):
    rng = np.random.default_rng(seed)
    m = int(rng.integers(1, 5))
    labels = ["", "west", "east"]
    data = [row(str(rng.integers(m)), rng.choice(labels)) for _ in range(16)]
    actual = ceiling(data)
    scores = []
    for answer in product(labels, repeat=m):
        y = [flags(r.answers, answer[int(r.title)]) for r in data]
        scores.append(measure(*np.asarray(y).sum(0), len(data)))
    assert np.isclose(max(r["f1"] for r in scores), actual["max_f1"])
    assert np.isclose(max(r["em"] for r in scores), actual["max_em"])
    assert actual["requests"] == len(Counter(r.request() for r in data))


def test_all_negative():
    x = ceiling([row("q"), row("r"), row("q")])
    assert x["max_em"] == 1
    assert x["max_f1"] == 0
