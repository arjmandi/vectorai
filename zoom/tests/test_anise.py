from itertools import product

import numpy as np
import pytest

from src.azalea_scope import contains, spread
from src.native import extension


def test_restricted_matches_all_legal_subsets():
    lib = extension("anise")
    rng = np.random.default_rng(1286)
    n = 7
    masks = [spread((i, i + 1) for i in range(n) if (s >> i) & 1) for s in range(1 << n)]
    for _ in range(160):
        room = masks[rng.integers(len(masks))]
        k = rng.integers(1, 4)
        width = rng.integers(1, n + 1)
        options = [
            v
            for v in masks
            if len(v) <= k and contains(room, v) and sum(b - a for a, b in v) <= width
        ]
        fixed = options[rng.integers(len(options))] if rng.random() < 0.5 else ()
        bounds = [tuple(sorted(rng.choice(n + 1, 2, replace=False))) for _ in range(10)]
        w = rng.integers(1, 20, len(bounds))

        def score(z, bounds=bounds, w=w):
            return sum(value for p, value in zip(bounds, w, strict=True) if contains(z, [p]))

        best = max(score(p) for p in options if contains(p, fixed))
        v = lib.restricted(bounds, w, fixed, room, width, k)
        assert tuple(v) in options and contains(v, fixed) and score(v) == best
    with pytest.raises(ValueError):
        lib.restricted([(0, 2)], [1], [(0, 1)], [(2, 3)], 2, 1)


def test_global_lower_upper_sandwich():
    n = 5
    rng = np.random.default_rng(402)
    planner = extension("anise").Navigator(list(range(n + 1)))
    masks = [spread((i, i + 1) for i in range(n) if (s >> i) & 1) for s in range(1 << n)]
    budget = [1, 2, 4]
    for slots in ([1, 1, 1], [1, 2, 3], [2, 2, 2]):
        fits = [
            [v for v in masks if len(v) <= k and sum(b - a for a, b in v) <= w]
            for k, w in zip(slots, budget, strict=True)
        ]
        paths = [(x, y, z) for x, y, z in product(*fits) if contains(y, x) and contains(z, y)]
        for trial in range(12):
            bounds = [tuple(sorted(rng.choice(n + 1, 2, replace=False))) for _ in range(10)]
            reward = rng.integers(1, 30, len(bounds))
            pin = [(0, 1)] if trial % 3 == 0 else []
            values = {
                v: sum(w for p, w in zip(bounds, reward, strict=True) if contains(v, [p]))
                for v in masks
            }
            exact = max(values[x] + values[y] + values[z] for x, y, z in paths if contains(x, pin))
            out, utility, index, calls = planner.solve(bounds, reward, pin, budget, slots, 1)
            assert all(
                all(
                    tuple(v) in fits[i] and contains(v, pin) and values[tuple(v)] == score[i]
                    for i, v in enumerate(row)
                )
                for row, score in zip(out, utility, strict=True)
            )
            assert 0 <= index < 12 and 1 <= calls <= 39
            forward, free, back, joint = map(sum, utility)
            assert max(forward, back) <= joint <= exact <= free
            for i in [0, 2, 3]:
                assert tuple(map(tuple, out[i])) in paths


def test_obligation_cost_and_guarded_spaces():
    m = extension("anise")
    _, u, _, _ = m.Navigator(list(range(8))).solve(
        [(0, 1), (4, 6)], [1, 3], [], [1, 2, 3], [1] * 3, 0
    )
    assert list(map(sum, u)) == [3, 7, 6, 6]
    out, _, _, _ = m.Navigator([0, 5, 8, 17]).solve([], [], [], [1, 4, 8], [1, 2, 3], 2)
    assert all(not x[0] for x in out)
    assert all(a in (0, 5, 8, 17) and b in (0, 5, 8, 17) for row in out for v in row for a, b in v)
