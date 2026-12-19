from types import SimpleNamespace

import numpy as np
import pytest

from src.fable import Path
from src.fable_features import assemble, overlaps, ranks
from src.fable_model import HEADS, RULES, Fit, LogChoice, additive, forecast, independent, laws

S = (
    "The new hat was blue.",
    "Where was the clever bird?",
    "A blue bird won a prize.",
    "It was a hat.",
)
Q = ("Where was the blue bird?", "What was the prize?", "How big was the planet?")


def panel(q=Q, d=S):
    return assemble(overlaps(SimpleNamespace(sections=d, queries=q)), {})


def test_no_cross_question_attention():
    p = panel()
    for i, x in enumerate(Q):
        v = panel([x])
        for name in ("local", "edge", "shared"):
            assert np.allclose(getattr(v, name)[0], getattr(p, name)[i], atol=2e-6)
    assert np.array_equal(ranks(np.array([[0.4, 0.4, 0.7, -0.2]])), [[1, 2, 0, 3]])
    assert p.local.shape[:2] == p.shape
    x = p.examples(np.array([1, 0]), np.array([1, 2]), np.array([2, 3]))
    assert np.isfinite(x).all()
    with pytest.raises(ValueError):
        p.examples(np.array([1]), np.array([2]), np.array([0]))


def test_responses():
    p = panel()
    a = Fit.rows(p, [[0, 2, 3], [2, 3], [1]])
    assert len(a.member) == 12
    assert np.nonzero(a.member)[0].tolist() == [0, 2, 3, 6, 7, 9]
    assert np.nonzero(a.first)[0].tolist() == [0, 6, 9]
    assert a.exposed.tolist() == [0, 2, 6, 9]
    assert a.more.tolist() == [1, 1, 1, 0]
    assert a.groups.tolist() == [3] and a.linked.tolist() == [0.0, 1.0, 0.0]
    b = Fit.rows(p, [[0], [2], [1, 3]])
    z = Fit.join([b, a])
    assert z.exposed.tolist() == [0, 6, 9, 12, 14, 18, 21]
    assert z.groups.tolist() == [2, 3]
    for k in HEADS:
        x, y, length = z.data(k)
        assert np.isfinite(x).all() and len(x) == len(y)
        if length is not None:
            assert sum(length) == len(y)
            assert np.allclose(np.add.reduceat(y, np.r_[0, np.cumsum(length[:-1])]), 1.0)
    with pytest.raises(ValueError):
        Fit.rows(p, [[2, 1], [1], [2]])


def test_grouped_loss():
    z = np.array([0.5, -1.0, -0.7, -0.2, 0.89])
    y = np.array([1.0, 0.0, 0.25, 0.25, 0.5])
    loss = LogChoice(y, [2, 3])
    g, h = loss(z, None)
    assert np.allclose(loss.probability(z), loss.probability(z + np.array([3, 3, 7, 7, 7])))

    def target(x):
        return -y @ np.log(loss.probability(x))

    for j in range(len(y)):
        u = np.zeros(len(y))
        u[j] = 1e-5
        assert abs(g[j] - (target(z + u) - target(z - u)) / 2e-5) < 1e-7
        assert abs(h[j] - (loss(z + u, None)[0][j] - loss(z - u, None)[0][j]) / 2e-5) < 1e-7


@pytest.mark.parametrize(
    "p", [[0.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.2, 0.3, 0.4], [0.18, 0.97, 0.0, 0.31]]
)
def test_independent_comparison(p):
    p = np.asarray(p)
    law = independent(p)
    for k in range(1, 1 << len(p)):
        sel = np.array([i for i in range(len(p)) if k >> i & 1])
        part = ~np.isin(np.arange(len(p)), sel)
        expected = p[sel].prod() * np.prod(1 - p[part]) / (1 - np.prod(1 - p))
        assert abs(law.prob(sel) - expected) < 1e-12
        assert abs(additive(p).completion(sel) - p[sel].sum() / p.sum()) < 1.0e-12


class Logit:
    def predict(self, x, **kwargs):
        return np.ones(len(x))


@pytest.mark.parametrize("n", [2, 3, 4])
def test_prediction_without_labels(n):
    p = panel(d=S[:n])
    scores, _ = forecast(p, {k: Logit() for k in HEADS})
    for key in RULES:
        paths = laws(scores, key)
        assert len(paths) == len(Q)
        for t in paths:
            assert isinstance(t, Path)
            assert np.allclose(t.start, 1 / n)
            assert np.allclose(t.step[0, 1:] / (1 - t.stop[0]), 1 / (n - 1))
            assert t.stop[-1] == 1.0


def test_degenerate_book():
    p = panel(["Which?"], ["Hat", "Bird"])
    assert np.isfinite(p.local).all()
    assert p.raw["bm25"].sum() == 0
    assert (
        Fit.rows(p, [[1]]).edges.shape[1]
        == p.examples(np.array([0]), np.array([0]), np.array([1])).shape[1]
    )
