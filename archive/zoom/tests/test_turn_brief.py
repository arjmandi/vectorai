from collections import Counter
from itertools import combinations

import numpy as np
import pytest

from src.turn_brief import alternate, ceilings, replace_group


@pytest.mark.parametrize("seed", range(140))
def test_best_control_word_count(seed):
    g = np.random.default_rng(seed)
    sizes = g.integers(1, 12, 10)
    ids = g.permutation(10).tolist()
    count = int(g.integers(1, 9))
    budget = int(g.integers(0, 40))
    out = replace_group(ids, sizes, budget, count)
    assert len(set(out)) == len(out) and list(out) == sorted(out)
    best = []
    same = []
    for j in range(len(ids) + 1):
        for v in combinations(ids, j):
            spent = sum(sizes[i] for i in v)
            if spent <= budget:
                best.append(spent)
                if j == count:
                    same.append(spent)
    if same:
        assert len(out) == count
    assert sum(sizes[i] for i in out) == max(same or best)


@pytest.mark.parametrize("seed", range(104))
def test_best_extracts(seed):
    g = np.random.default_rng(seed)
    pars = [g.integers(0, 5, g.integers(0, 12)).tolist() for _ in range(4)]
    r = g.integers(0, 5, g.integers(1, 6)).tolist()
    exact = ceilings(pars, r)
    spans = [p[i:j] for p in pars for j in range(1, len(p) + 1) for i in range(j)]
    best = max(
        [2 * sum((Counter(q) & Counter(r)).values()) / (len(q) + len(r)) for q in spans] + [0.0]
    )
    assert abs(exact["span"] - best) < 1.0e-12
    assert exact["exact"] == (r in spans)
    assert exact["span"] <= exact["bag"] <= 1.0


def test_control_disjoint():
    views, work = alternate([[19], [19, 20, 21], [19, 20, 21, 22]], [1] * 30, list(range(19)), 4)
    assert views[0] == (19,) and views[1] == views[2][:3]
    assert len(set(views[-1])) == 4 and not set(views[-1]) & {20, 21, 22}
    assert [z["issued"] for z in work] == [2, 1]
    with pytest.raises(ValueError):
        alternate([[1], [1, 2]], [1] * 4, [0, 1], 3)
    with pytest.raises(ValueError):
        replace_group([0, 0], [1], 1, 1)
    with pytest.raises(ValueError):
        ceilings([[]], [])
