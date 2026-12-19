from itertools import product

import numpy as np
import pytest

from src.clause_data import Answers, Book
from src.clause_metric import pr
from src.clean_rule import choose_threshold, display
from src.clean_stat import averages, facts, macro_resample, pooled_ap, ranking


@pytest.mark.parametrize("seed", range(140))
def test_exact_ap(seed):
    g = np.random.default_rng(seed)
    n, m = g.integers(10, 110), g.integers(1, 8)
    docs = g.integers(m, size=n)
    y = g.uniform(size=n) < 0.35
    score = g.integers(12, size=n) / 12.0
    if not y.any():
        y[0] = 1
    w = g.multinomial(m, np.full(m, 1 / m), size=10).astype(np.int32)
    expected = []
    for row in w:
        ids = np.repeat(np.arange(n), row[docs])
        expected.append(pr(y[ids], score[ids])[0])
    np.testing.assert_allclose(pooled_ap(docs, y, score, w), expected, atol=1.0e-14)
    tau, f = choose_threshold(y, score)
    brute = max((2 * (y & (score >= v)).sum() / (y.sum() + (score >= v).sum()), v) for v in score)
    assert brute == (f, tau)


@pytest.mark.parametrize("seed", range(45))
def test_all(seed):
    g = np.random.default_rng(seed)
    k = 3
    d = 4
    n = 5
    book = Book(
        "unit",
        tuple(range(k)),
        (),
        tuple(range(d)),
        tuple("word" for _ in range(d)),
        tuple("a " * w for w in g.integers(10, 181, n * d)),
        np.arange(d + 1) * n,
    )
    y = g.uniform(size=(n * d, k)) < 0.17
    y[0] = True
    y[-n:] = False
    label = y.reshape(d, n, k).any(1) * g.integers(1, 3, (d, k))
    a = Answers(label, y)
    scores = g.integers(0, 8, size=y.shape) / 8.0
    sig = g.integers(1, 3, y.shape)
    add, rank = display(book, scores)
    assert np.all(add[:-1] <= add[1:])
    assert np.all(rank[:-1] <= rank[1:])
    choices = np.array(list(product([0, 1], repeat=n)))
    for r in book.rows:
        for j in range(k):
            pay = scores[r, j]
            lock = np.ones(n, bool)
            for i, cap in reversed(list(enumerate((48, 112, 224)))):
                ok = (choices <= lock).all(1) & (choices @ book.words[r] <= cap)
                lock = add[i, r, j]
                assert np.isclose(lock @ pay, np.max(choices[ok] @ pay))
    v = facts(book, a, scores, sig, 0.5, dict(add=add, rank=rank))
    idx = np.ones(d, bool)
    avg = averages(v, idx)
    assert sum(v["tp"]) == ((scores >= 0.5) & y).sum()
    assert avg["signed"] <= avg["f1"]
    assert np.isclose(avg["add"], avg["add_48"] / 3 + avg["add_112"] / 3 + avg["add_224"] / 3)
    r = ranking(book, a, scores, idx)
    estimate = macro_resample(book, a, scores, idx[None].astype(int))[0]
    assert np.isclose(estimate, r["topic_ap"])
    with pytest.raises(ValueError):
        facts(book, a, scores, sig * 0, 0.5, dict(add=add))
