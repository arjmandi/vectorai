from types import SimpleNamespace

import numpy as np
import pytest

from experiments.reciprocal_select import evaluate, select
from src.reciprocal_grade import Labels, answer, populations
from src.reciprocal_view import COUPLED, MATCHED, WIDTHS, Predictions, Reading


@pytest.mark.parametrize("seed", range(24))
def test_priority(seed):
    rng = np.random.default_rng(seed)
    n = 30 + seed
    ids = rng.permutation(n)
    v = rng.integers(0, 5, n)
    w = rng.integers(1, 200, n)
    ref = np.array([a for b, a in sorted(zip(-v, ids, strict=True))])
    view = Reading(ids, v)
    for k in (3, 10, 32, 63):
        np.testing.assert_array_equal(view.rank(k), ref[:k])
    selected, levels = view.menu(w, 0)
    prior = []
    for a, limit in zip(levels, WIDTHS, strict=True):
        for j in ref:
            if j not in prior and sum(w[prior]) + w[j] <= limit:
                prior.append(j)
        np.testing.assert_array_equal(selected[:a], prior)


@pytest.mark.parametrize("seed", range(12))
def test_both_recipes(seed):
    rng = np.random.default_rng(seed)
    n = 680
    q = SimpleNamespace(
        ids=np.arange(512)[None, :],
        scores=rng.normal(size=(1, 512)),
        original=rng.normal(size=(1, 512)),
        cost=rng.integers(20, 50, size=(1, 512)),
    )
    count = (q.cost[0] >= 30).sum()
    e = 8 * (2 * n - 9)
    trial = dict(
        ids=np.arange(n)[None, :],
        count=[count],
        marginal=rng.normal(size=(1, n)),
        linked=rng.normal(size=(1, e)),
        separate=rng.normal(size=(1, e)),
    )
    options = dict.fromkeys((*COUPLED, MATCHED), 4)
    state = Predictions(q, 0, trial)
    choices, log = state.solve(options)
    np.testing.assert_array_equal(choices[MATCHED].scores, choices["one"].scores)
    assert len(log) == 4 and len(choices["filtered"].scores) == count
    for v in choices.values():
        idx = v.rank(32)
        assert len(set(idx)) == 32
        selected, sz = v.menu(np.ones(n, dtype=int), 1, True)
        assert len(selected) == sz[0] == 32


def test_aliases():
    x = SimpleNamespace(
        book=25,
        qs=["q", "q2"],
        docs=["a", "b", "a", "c"],
        ids=np.array([[0, 1], [1, 3]]),
        cost=np.ones((2, 2), int),
    )
    meta = dict(hops=[2, 2], target=[[0, 1], [2, 3]], aligned=[[0, 2], [3], [0, 2], []])
    y = Labels.from_edition(x, meta)
    assert answer(y.support[0], 2, [0, 2]) == (0, 0.5)
    assert answer(y.support[0], 2, [0, 2, 3]) == (1, 1)
    t = y.grade(np.array([[0, 2, 3, -1], [0, 2, 1, -1]]))
    np.testing.assert_array_equal(t[:, 0], [1, 0])
    np.testing.assert_array_equal(t[:, 1], [1, 0.5])
    np.testing.assert_array_equal(t[:, 7], [1, 0])
    assert y.verify_sets()["omitted"].all()
    assert populations(y.verify_sets())["primary"].sum() == 1


def test_policy_selection_uses_all_titles():
    v = {}
    for j in range(8):
        result = {("test", 0.25): [(0, 0), (0, 0.1)], ("test", 1): [(1, 1), (0, 0.2)]}
        both = np.array([True, True])
        v[j] = evaluate(j, "strength", result, both, both)
    assert select([r for a in v.values() for r in a]) == {"test": 1}
    with pytest.raises(ValueError):
        select(v[0])
