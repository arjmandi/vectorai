import numpy as np
import pytest
from scipy.special import expit, logit

from src.claim_mask import Requirements
from src.clause_data import Book
from src.obligation import (
    ASSOCIATIONS,
    Inputs,
    aligned,
    facts,
    folds,
    grades,
    losses,
    neighbor,
    transitions,
)


@pytest.mark.parametrize("seed", range(47))
def test_preserve_margins_and_conditional_odds(seed):
    g = np.random.default_rng(seed)
    left, right = expit(g.uniform(-13.8, 13.8, (2, 2048)))
    beta = g.uniform(0, 12, len(right))
    p, q = aligned(left, right, beta)
    assert np.all((0 < p) & (p <= right) & (right <= q) & (q < 1))
    np.testing.assert_allclose(p + (q - p) * left, right, rtol=0, atol=2e-16)
    np.testing.assert_allclose(logit(q) - logit(p), beta, rtol=0, atol=2.0e-5)


@pytest.mark.parametrize("rule", ASSOCIATIONS)
def test_preserve_every_marginal_when_relations_change(rule):
    g = np.random.default_rng(16)
    ids = np.array([0, 5, 6, 9, 65])
    margin = g.uniform(0.001, 0.99, (65, 3))
    edge = g.normal(0, 10, margin.shape)
    p, q = transitions(margin, edge, ids, rule)
    for i, j in zip(ids[:-1], ids[1:], strict=True):
        assert np.all(p[i] == margin[i]) and np.all(q[i] == margin[i])
        for k in range(3):
            m = Requirements(p[i:j, k], q[i:j, k], np.ones(j - i, int)).marginal()
            np.testing.assert_allclose(m, margin[i:j, k], atol=1.0e-14)
    y = g.random(margin.shape) < margin
    assert np.isfinite(losses(y, margin, edge, ids)[rule])


def test_context_seams_and_score_features():
    g = np.random.default_rng(89)
    b = Book("dev", ("a", "b"), (), (1, 2), ("abc", "def"), tuple(["x"] * 5), np.array([0, 1, 5]))
    s = g.normal(size=(2, 5, 2, 4))
    x = Inputs.shared(b, s)
    first, doc = facts(b, x)
    last, next_ = neighbor(x.score, b.ptr)
    assert np.all(last[[0, 1]] == -8) and np.all(next_[[0, 4]] == -8)
    np.testing.assert_allclose(next_[1:4], x.score[2:5])
    s[:, 0] += 20
    y = Inputs.shared(b, s)
    second, after = facts(b, y)
    assert np.array_equal(first[1:], second[1:]) and np.array_equal(doc[1:], after[1:])
    options = dict(grades(x, dict(present=x.mention, positive=x.sign)))
    assert np.array_equal(options["raw"], x.guess)
    assert len(options) == 37
    assert folds(["Abc  word ", "abc word"])[0] == folds(["Abc  word ", "abc word"])[1]


def test_reject_bad_transitions():
    for x, y, z in [(0, 0.2, 1), (0.2, 1, 1), (0.5, 0.2, 12.1), (0.6, 0.4, -0.01)]:
        with pytest.raises(ValueError):
            aligned(x, y, z)
