import numpy as np

from src.azalea_scope import Guard
from src.hazel import Tree
from src.hazel_first import ranking, reachable, survive


def test_censoring_and_extreme_logits():
    for k in [0, 1, 7, 112]:
        ends = np.random.default_rng(k).uniform(-600, 0, (k, 2))
        terminal = np.arange(k) == k - 1
        stop, remaining, gap = survive(ends, terminal)
        assert abs(stop.sum() + remaining - 1) < 1e-12 and gap < 1e-12
        if k:
            assert stop[-1] == 0
    probs, left, _ = survive(
        np.log([[0.5, 0.5], [0.25, 0.75], [0.5, 0.5]]), np.array([False, False, True])
    )
    np.testing.assert_allclose(probs, [0.5, 0.125, 0])
    assert abs(left - 0.375) < 1e-12


def test_site_needs_one_passage_and_the_literal_boundary():
    g = Guard.make("It never rained. He left. It snowed.".split())
    assert reachable(g, [(1, 2, 0)], 0, 1, 7)["guard_48"] == 1
    assert reachable(g, [(1, 2, 0)], 0, 1, 7)["bounded_48"] == 0
    assert reachable(g, [(1, 2, 0)], 0, 1, 1)["plain_48"] == 0
    assert reachable(g, [(1, 2, 0)], 1, 1, 7)["plain_48"] == 0


def test_absorbing_singletons_and_ambiguous_starts():
    data = np.array([[1] * 6, [1] * 6, [2] * 6, [3] * 6])
    t = Tree.make(data)
    scores = np.log([0.5, 0.3, 0.1] + [0.6] * 5)
    z, p = ranking(t, scores)
    np.testing.assert_array_equal(z[1], 0)
    np.testing.assert_array_equal(z[3], 2)
    np.testing.assert_allclose(p, np.array([0.25, 0.25, 0.3, 0.1]) / 0.9)
