from itertools import product

import numpy as np

from src.acacia_path import Market


def example(rng):
    # Arbitrary gaps with repeated candidate containment, including an empty excerpt.
    v = [(), ((0, 48),), ((23, 70),), ((15, 195),), ((24, 36), (38, 55)), ((4, 29), (30, 99))]
    for _ in range(10):
        a, b, c, d = sorted(map(int, rng.choice(214, 4, replace=False)))
        v.append(((a, b), (c, d)))
    return tuple(sorted(set(v)))


def test_runner_and_joint_ties_by_enumeration():
    rng = np.random.default_rng(411)
    for _ in range(45):
        views = example(rng)
        m = Market.make(views)
        physical = [{j for a, b in t for j in range(a, b)} for t in views]
        s = rng.integers(0, 5, len(views), dtype="i8")
        paths, delta = m.choose(s)
        ids = [[i for i, q in enumerate(physical) if len(q) <= w] for w in (48, 112, 224)]
        for j, k in enumerate(ids):
            best = sorted(k, key=lambda i: -s[i])
            assert best[0] == paths[0, j]
            assert delta[j] == s[best[0]] - s[best[1]]
        opt = sorted(
            (-int(s[i] + s[j] + s[k]), (i, j, k))
            for i, j, k in product(*ids)
            if physical[i] <= physical[j] <= physical[k]
        )
        assert opt[0][1] == tuple(paths[2])
        assert opt[1][0] - opt[0][0] == delta[3]


def test_empty_only_and_no_shortest_prefix():
    for views in (((),), (((0, 24),), ((99, 179),))):
        x = Market.make(views)
        s = np.arange(len(views), dtype="i8")
        y, d = x.choose(s)
        assert tuple(y[2]) == (0, 0, 0)
        assert d[3] == -1
        assert d[0] == -1
