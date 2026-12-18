from itertools import product

import numpy as np
import pytest

from src.azalea_scope import contains, spread
from src.basil import length, plan
from src.native import extension


def powerset(cuts):
    return [
        spread(
            [
                (a, b)
                for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:], strict=True))
                if m & (1 << i)
            ]
        )
        for m in range(1 << (len(cuts) - 1))
    ]


def test_best_bit_vector_over_every_short_path():
    rng = np.random.default_rng(90512)
    for cuts in (list(range(7)), [0, 1, 3, 7, 9, 10, 13]):
        budgets = [2, 4, 5] if cuts[-1] == 6 else [3, 6, 9]
        b = extension("pepper").Build(cuts, budgets)
        menu = powerset(cuts)
        have = {(x, y): contains(x, y) for x in menu for y in menu}
        legal = [[z for z in menu if length(z) <= w and len(z) <= 3] for w in budgets]
        paths = [(x, y, z) for x, y, z in product(*legal) if have[y, x] and have[z, y]]
        for _ in range(40):
            must = paths[rng.integers(len(paths))]
            fixed = tuple(r if rng.random() < 0.54 else () for r in must)
            feasible = [q for q in paths if all(have[x, y] for x, y in zip(q, fixed, strict=True))]
            events = [menu[i] for i in rng.integers(1, len(menu), size=9)]
            order = rng.permutation(len(events) * 3)

            def grade(z, events=events, order=order, have=have):
                return tuple(int(have[z[u % 3], events[u // 3]]) for u in order)

            want = max(map(grade, feasible))
            for pad in (False, True):
                new, hits, _ = b.ordered(fixed, events, order.tolist(), 0, pad)
                answer = tuple(tuple(t) for t in new)
                assert answer in feasible and tuple(hits) == grade(answer) == want


def test_with_future_pressure_and_many_gaps():
    rng = np.random.default_rng(4221)
    n = 72
    budgets = (8, 15, 28)
    b = extension("pepper").Build(list(range(n + 1)), budgets)
    for _ in range(100):
        evt = [
            spread([(int(p), int(p) + 1) for p in rng.integers(n, size=rng.integers(1, 7))])
            for _ in range(15)
        ]
        must = [(), (), ()]
        keys = rng.permutation(len(evt) * 3)
        expected = []
        for k in keys:
            candidate = must.copy()
            candidate[k % 3] = spread(candidate[k % 3] + evt[k // 3])
            ok = plan(candidate, budgets) is not None
            if ok:
                must = candidate
            expected.append(int(ok))
        path, actual, _ = b.ordered([[], [], []], evt, list(keys), 3, True)
        assert expected == actual
        assert all(contains(x, y) for x, y in zip(path, must, strict=True))


def test_duplicate_mass_and_level_order():
    b = extension("pepper").Build(list(range(10)), [1, 2, 4])
    v, t, s = b.menu(
        [[], [], []],
        [[(1, 2)], [(1, 2)], [(4, 5)], [(1, 2), (4, 5)]],
        [0.23, 0.22, 0.40, 0.30],
        24,
        5,
        list(range(6)),
    )
    assert len(v) == len(t) == 6
    for j, path in enumerate(v):
        assert contains(path[0], [(1, 2)]) and contains(path[1], [(4, 5)])
        np.testing.assert_allclose(s[j * 3 : j * 3 + 3], [0.45, 1.15, 1.15])


def test_reject_broken_sentence_boundaries_and_impossible_promises():
    m = extension("pepper").Build([0, 5, 7, 8], [1, 2, 4])
    with pytest.raises(ValueError):
        m.ordered([[], [], []], [[(4, 5)]], [0], 3, True)
    with pytest.raises(ValueError):
        m.ordered([[(0, 5)], [], []], [], [], 3, True)


def test_distinct_components_are_not_forced_to_buy_the_gap():
    m = extension("pepper").Build([0, 2, 7, 9], [4, 6, 9])
    z, ok, _ = m.ordered([[], [], []], [[(0, 2), (7, 9)], [(0, 9)]], [0, 3, 4, 5], 2, True)
    assert ok == [1, 0, 0, 1] and z[0] == [(0, 2), (7, 9)] and z[-1] == [(0, 9)]
    assert m.menu([[], [], []], [], [], 10, 1, [0])[0][0][0] == [(0, 2)]


def test_supervised_variants_are_not_exposed_and_controls_match():
    from src.pepper import CASES, DIRECT, MAIN_ID, NAMES, SAFE

    assert len(set(NAMES)) == len(CASES) == 260
    assert SAFE[MAIN_ID] and not DIRECT[MAIN_ID]
    for j, c in enumerate(CASES):
        if not DIRECT[j]:
            for k in ("plain_arithmetic", "one", "crop"):
                d = NAMES.index(c.name.replace("_solve_", f"_{k}_"))
                assert DIRECT[d] and SAFE[d] == SAFE[j]
