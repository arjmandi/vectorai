from itertools import combinations

import numpy as np
import pytest

from src.discourse import geometry
from src.folding import History
from src.refraction import context_features, expand, fold, fold_blocks
from src.views import connect


@pytest.mark.parametrize("seed", range(16))
def test_exact_tiling(seed):
    rng = np.random.default_rng(seed)
    n = 7
    g = connect([list(combinations(range(n), k)) for k in [1, 2, 4]])
    lens = rng.integers(10, 48, n)
    scores = [rng.integers(-4, 7, len(s)) / 16 for s in g.vertices]
    h = History(g.vertices, lens)
    for cap in [sum(np.sort(lens)[:4]), sum(lens)]:
        for eps in [0, 0.24, 0.25]:
            expected = h.choose(h.utility(scores), cap, allowance=eps).index
            assert fold_blocks(g.vertices, lens, scores, cap, eps, 5) == expected
            assert fold(g, lens, scores, cap, eps, 7) == expected


@pytest.mark.parametrize("n", [1, 6, 40])
def test_state_budgets(n):
    rng = np.random.default_rng(n)
    lens = rng.integers(5, 77, n)
    f = dict(
        lens=lens,
        first_joint=rng.random((n, 3)),
        markers=rng.random((n, 4)),
        layout=rng.random((n, 19)),
        sent_x=rng.random((n, 12)),
        signals=rng.random((n, 53)),
    )
    geo = geometry(f, rng.random((n + 1, 36)))
    base = connect([[()], [()], [()]])
    val = rng.random((n, 3))
    g = expand(base, f, val)
    for j, (states, cap) in enumerate(zip(g.vertices, [48, 112, 224], strict=True)):
        assert all(sum(lens[list(s)]) <= cap for s in states)
        assert np.isfinite(context_features(states, f, geo, val, j)).all()
