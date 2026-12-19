from itertools import product

import numpy as np
import pytest

from src.story_field import compile_story, credit, regions, tree
from src.story_signals import signals
from src.story_text import Edition, intervals


@pytest.mark.parametrize("seed", range(56))
def test_laminar_mixed_sign_envelope(seed):
    rng = np.random.default_rng(seed + 86)
    n = rng.integers(2, 9)
    c = rng.integers(1, 8, n)
    b = rng.integers(1, 5, n) * c
    adj = rng.integers(0, 5, n - 1)
    leaf = rng.integers(2, size=n - 1) > 0
    adj[leaf] = 0
    g = np.r_[0, leaf.cumsum()]
    g2 = g // 2
    params = [(g, 1.0, 2.0), (g2, 2.0, 4.0), (g2 // 2, 1.3, 1.0)]
    root = tree(c, b, adj, params)
    path = root.path()
    masks = np.array(list(product([0, 1], repeat=n)), int)
    amount = masks @ c
    val = np.array([root.utility(np.flatnonzero(m)) for m in masks])
    for g0, _, _ in params:
        for i in np.unique(g0):
            ix = np.flatnonzero(g0 == i)
            a, b0 = ix[[0, -1]]
            branch = root.path(a, b0 + 1)
            assert np.array_equal(path.order[g0[path.order] == i], branch.order)
    for k, t in enumerate(path.price):
        oracle = (val - t * amount).max()
        for j in [k, k + 1]:
            chosen = path.order[: path.stop[j]]
            value = root.utility(chosen)
            assert value == pytest.approx(path.gain[j])
            assert value - t * sum(c[chosen]) == pytest.approx(oracle)
    for budget in range(c.sum() + 1):
        a, b0 = path.bounds(budget)
        actual = val[amount <= budget].max()
        assert a <= actual + 1e-8 and actual <= b0 + 1e-8
        _, chosen = path.cut(budget)
        assert np.isclose(root.utility(chosen), a)
        if budget in path.exposure:
            assert abs(a - actual) < 1e-8


def test_qualified_gaps_and_sentence_cuts():
    text = " \tA red bird.\r\n\r\nA red bird. Later she called home.\nEnd here.  "
    assert intervals(text, ["bird", "A red bird.", "Later   she called home."]) == [
        None,
        False,
        (6, 10),
    ]
    ed = Edition.parse(text, [(3, 10)])
    assert ed.ranges == [(0, 1, False), (1, 3, True), (3, 4, False)]
    assert ed.excerpts([0, 2]) == [
        dict(text=v, start=text.index(v), end=text.index(v) + len(v))
        for v in ["A red bird.", "Later she called home."]
    ]
    assert ed.excerpts(range(4))[0]["text"] == text
    with pytest.raises(ValueError):
        Edition.parse(text, [(1, 4), (2, 5)])
    with pytest.raises(ValueError):
        Edition.parse("\n")
    with pytest.raises(ValueError):
        tree([2, 4], [1, 1], [1], [([0, 1], 1, 1)])
    with pytest.raises(ValueError):
        tree([2, 4], [1, 1], [0], [([0, 0], 1, 1), ([0, 1], 1, 1)])
    for s in ("I.", "Yes!", "a of the", "\tÉté!?  ___", text):
        d = Edition.parse(s)
        z = signals(d)
        score = credit(np.ones((len(d), 6)))
        result = compile_story(d.costs, d.section, z["adj"], score)
        for k in ("extra", "central", "adj", "local"):
            assert np.isfinite(z[k]).all()
        assert result.path().exposure[-1] == len(s.split())


def test_indivisible_and_nonsupermodular():
    x = tree([1, 1, 1], [1, 1, 1], [4, 0], [([0, 0, 1], 2.0, 0.75), ([0, 0, 0], 1.0, 1.0)])
    f = x.utility
    assert f([0, 1]) > f([0]) + f([1])
    assert f([0, 1, 2]) < f([0, 1]) + f([2])
    assert x.path().cut(1)[1].size == 0
    seq = regions(np.array([1, 2, 1, 2, 1, 2]), [0, 0, 0, 1, 1, 1], size=3)
    assert np.array_equal(seq, [0, 0, 1, 2, 2, 3])
