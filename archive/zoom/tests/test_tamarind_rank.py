import numpy as np
import pytest

from src.tamarind_rank import assess_positions, one
from src.tamarind_search import LEX, K, normalize_scores


def test_independent_lexical_and_dense_rankings():
    g = np.random.default_rng(411)
    q = g.normal(size=(11, 6))
    d = g.normal(size=(71, 6))
    lex = normalize_scores(g.integers(0, 5, size=(11, 71)).astype(float))
    ranks = one(q, d, lex, 4)
    for k, r in enumerate(LEX):
        actual = q @ d.T
        if r:
            actual = (actual - actual.mean(1)[:, None]) / actual.std(1)[:, None] + r * lex
        expect = np.argsort(-actual, kind="stable")[:, :K]
        assert np.array_equal(expect, ranks[k])
        assess_positions(ranks[k], len(d))
    ranks[1, 2, 7] = ranks[1, 2, 3]
    with pytest.raises(ValueError):
        assess_positions(ranks[1], len(d))
    with pytest.raises(ValueError):
        assess_positions(ranks[2], 4)


def test_ties_across_last_position():
    e = np.ones((20, 4))
    got = one(e, np.ones((25, 4)), np.zeros((20, 25)))
    assert np.all(got == np.arange(24))
