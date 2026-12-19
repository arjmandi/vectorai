from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from src.finish_field import Catalog, Field, windows
from src.finish_tree import search, verify


@pytest.mark.parametrize("seed", range(140))
def test_exhaustive_alternatives(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(2, 6))
    f = Field(g.random(n), g.random(n) * 0.1, g.random(4))
    sizes = [g.integers(1, 10, int(g.integers(2, 4))) for _ in range(n)]
    menus = []
    for a in sizes:
        previous = g.random(len(a)) < 0.1
        menus.append(windows(a, g.dirichlet(np.ones(len(a))), g.random(), previous))
    budget = int(g.integers(0, 23) + sum(m.fee.min() for m in menus))
    selected = Catalog(menus).optimize(f, budget, 2).selected[-1]
    exact = 0.0
    for plan in product(*(range(len(m.fee)) for m in menus)):
        if sum(m.fee[k] for m, k in zip(menus, plan, strict=True)) <= budget:
            exact = max(exact, f.value([m.cover[k] for m, k in zip(menus, plan, strict=True)]))
    for k in (1, 2, 20):
        tree, result = search(f, menus, budget, k, coarse=selected if seed % 2 else None)
        assert 1 <= result.leaves <= k
        assert verify(f, menus, budget, tree) == result
        assert len(tree) == result.leaves * 2 - 1
        score = f.value([m.cover[k] for m, k in zip(menus, result.plan, strict=True)])
        assert score <= exact + 1e-12
        if result.exact:
            assert abs(score - exact) < 1e-11
        assert score + result.gap / result.scale + 1e-12 >= exact
        with pytest.raises(ValueError):
            verify(f, menus, budget, tree[:-1])
        with pytest.raises(ValueError):
            verify(f, menus, budget, tree + [tree[0]])
        bad = deepcopy(tree)
        bad[-1][0][0] = 2000000
        with pytest.raises(ValueError):
            verify(f, menus, budget, bad)


def test_claim_at_a_tie_cannot_hide_a_branch():
    f = Field(np.ones(3), np.ones(3), np.zeros(4))
    menus = [windows([1, 1], [0.5, 0.5], whole=0) for _ in range(3)]
    nodes, r = search(f, menus, 3, 200)
    assert r.exact and r.lower == r.upper
    assert verify(f, menus, 3, nodes) == r
    with pytest.raises(ValueError):
        verify(f, menus, 3, [[0, 0], *nodes])
    with pytest.raises(ValueError):
        verify(f, menus, 3, [[0, 4], *nodes])
