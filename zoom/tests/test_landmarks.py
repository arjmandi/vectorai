from itertools import combinations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.landmarks import Dictionary, assignment, certify, evaluate, parameters


@pytest.mark.parametrize("seed", range(30))
def test_certified(seed):
    rng = np.random.default_rng(seed)
    q = csr_matrix(rng.integers(0, 4, (28, 29)))
    n = 2 + seed % 9
    x = rng.random((n, 29)) * (rng.random((n, 29)) <= 0.7)
    a = csr_matrix(x)
    r = a.copy()
    r.data = rng.integers(1, 20, len(a.data))
    direct = (q @ a.T).toarray()
    scores, depth, visits = certify(q, a, r, (1, 4, 8, 12, 16, None))
    assert np.array_equal(direct.argmax(1), scores.argmax(1))
    assert (visits <= q.sign() @ np.bincount(a.indices, minlength=a.shape[1])).all()
    assert min(depth) >= 0


def test_repeated_code():
    texts = ["Zeta year aaaaaa down cross Jane", "Jane one two trees trees", "rain two year lion"]
    d = Dictionary.build(texts)
    # Force noncanonical column order in two rows, then normalize repeatedly.
    labels = d.learn([["Jane", "down"], ["trees"], ["year", "lion"]])
    assert labels.shape[0] == len(d.keys)
    assert np.allclose(labels[0], [0.0, 0.0])
    q = parameters(d, d.queries(["trees year cross", "Jane lion", "nothing"]), "cosine")
    before = {k: v.copy() for k, v in vars(d).items() if isinstance(v, np.ndarray)}
    y = []
    for _ in range(3):
        coef, order = assignment(d, labels, dict(score="tfidf", admit="own"))
        y.append(evaluate(d, q, coef, order, None, True))
        for k, v in before.items():
            assert np.array_equal(v, getattr(d, k)), k
    assert np.allclose(y, y[0])
    assert (y[0][-1] == 0).all()
    for i, (doc, start, end) in enumerate(zip(d.doc, d.start, d.end, strict=True)):
        assert d.queries([texts[doc][start:end]])[0, d.keys[i]] == 1.0


def test_admission():
    d = Dictionary.build(["one two three", "two four five"])
    p = d.learn([["one", "one two"], ["two four", "five"]])
    for name in ("positive", "margin"):
        coef, rank = assignment(d, p, dict(score="bm", admit=name))
        gain = coef * (p[:, 0] - (p[:, 1] if name == "margin" else 0))
        for i in range(2):
            ix = np.flatnonzero(d.doc == i)
            for k in (1, 2):
                assert gain[ix[rank[ix] <= k]].sum() == pytest.approx(
                    max(sum(gain[list(group)]) for group in combinations(ix, k))
                )


def test_ties():
    x = csr_matrix([[1.0, 1.0], [1.0, 1.0]])
    q = csr_matrix([[1.0, 2.0], [0.0, 0.0]])
    scores, b, _ = certify(q, x, x, (1, None))
    assert (b == 1).all()
    assert np.array_equal(scores[:, 0], scores[:, 1])
    with pytest.raises(ValueError):
        certify(q, -x, x, (1, None))
