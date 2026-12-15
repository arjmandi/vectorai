from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from src.landmarks import LIMITS, Dictionary, assignment, evaluate, parameters
from src.surprise import Batch, Chosen, Recipe, bernoulli, counts, divergence


@pytest.mark.parametrize("seed", range(19))
def test_aggregate(seed):
    rng = np.random.default_rng(seed)
    texts = [" ".join("t%d" % i for i in rng.integers(0, 200, n)) for n in (33, 55, 7, 320, 61)]
    d = Dictionary.build(texts)
    q = d.queries([*texts, "New vocabulary", "t7", "t7 t7 t7", "t9 t44 t95", ""])
    pred = rng.uniform(0.01, 0.88, (len(d.keys), 2))
    w = Chosen(d, pred)
    e = Batch(w, q)
    base = Recipe()
    for law in [
        base,
        Recipe("tfidf", "tfidf", "log", 0, "cosine"),
        Recipe("signal", "poisson", "term", 0.5, "poisson"),
        Recipe("information", "odds", "binary", 0, "bernoulli"),
        Recipe("specific", "rsj", "sqrt", 0.33, "full"),
        Recipe("shared", "bm", "term", 0.66, "white", 0.5, 0.4),
        Recipe("contrast", "lift", "binary", 1.3, "energy", 0.75, 0.66),
        replace(base, norm="length"),
    ]:
        y = e.solve(law)
        r = q.copy()
        r.data = counts(q.data, law.read)
        for k, cap in enumerate(LIMITS):
            v, b, h, keep = w.linear(law, cap)
            expected = (r @ d.records(v).T).toarray() + np.asarray(r.sum(1)) * b + h
            np.testing.assert_allclose(y[k], expected, atol=2e-6)
            if law in [base, Recipe("tfidf", "tfidf", "log", 0, "cosine")]:
                a, rank = assignment(
                    d, pred, dict(score=law.weight, admit="own" if law != base else "positive")
                )
                ready = parameters(d, q, "cosine" if law != base else "binary")
                classic = evaluate(d, ready, a, rank, cap, law != base)
                np.testing.assert_allclose(y[k], classic, atol=1e-10)
            assert all(
                i == min(j, cap or j)
                for i, j in zip(
                    np.bincount(d.doc[keep], minlength=w.n), np.diff(d.ptr), strict=True
                )
            )


@pytest.mark.parametrize("seed", range(25))
def test_projection(seed):
    rng = np.random.default_rng(seed)
    v = rng.uniform(0.001, 0.999, (10, 2))
    a, b, u = bernoulli(v)
    p, q = v.T
    np.testing.assert_allclose(p * a + b, u, atol=1e-12)
    np.testing.assert_allclose(a + b, np.log(p / q))
    np.testing.assert_allclose(b, np.log((1 - p) / (1 - q)))
    for k in range(1, 6):
        order = np.argsort(-u)[:k]
        assert (
            u[order].sum()
            >= max(np.sum(u[list(c)]) for c in combinations(range(len(p)), k)) - 1e-11
        )


def test_bad():
    with pytest.raises(ValueError):
        divergence([0.1], [1.0])
