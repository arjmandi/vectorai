from itertools import product

import numpy as np

from src.azalea_scope import contains, spread
from src.basil import length, levels, minimal, plan


def sequences(n):
    return [spread([(i, i + 1) for i in range(n) if (bits >> i) & 1]) for bits in range(1 << n)]


def test_minimal_covers_exhaustive():
    menu = sequences(7)
    for limit in (1, 2, 3):
        for required in menu:
            legal = [z for z in menu if len(z) <= limit and contains(z, required)]
            brute = {z for z in legal if not any(w != z and contains(z, w) for w in legal)}
            for budget in (3, 6, 7):
                assert set(minimal(required, budget, limit)) == {
                    z for z in brute if length(z) <= budget
                }


def test_paths_by_enumeration():
    rng = np.random.default_rng(8569)
    menu = sequences(5)
    for limit in (1, 2, 3):
        budgets = (2, 3, 4)
        by_width = [[z for z in menu if len(z) <= limit and length(z) <= k] for k in budgets]
        inclusion = {(x, y): contains(x, y) for x in menu for y in menu}
        paths = [(x, y, z) for x, y, z in product(*by_width) if inclusion[y, x] and inclusion[z, y]]
        for _ in range(120):
            key = [menu[i] for i in rng.integers(len(menu), size=3)]
            truth = any(all(inclusion[t, u] for t, u in zip(z, key, strict=True)) for z in paths)
            assert (plan(key, budgets, limit) is not None) == truth


def test_an_early_hit_needs_a_later_extension():
    required = ((), ((8, 9),), ((0, 1), (8, 9)))
    target = [((4, 5),)]
    params = ((1, 2, 3), 2)
    assert levels(required, target, "local", *params) == (1, 1, 0)
    assert levels(required, target, "prefix", *params) == (1, 1, 0)
    assert levels(required, target, "path", *params) == (0, 0, 0)


def test_cheapest_early_bridge_can_prevent_a_later_path():
    # Earlier cheapest choice fills the first gap. Later it is better to have paid
    # for the second gap because the later commitment already fills it.
    first = ((0, 1), (3, 4), (7, 8))
    later = ((0, 1), (3, 8))
    hits = list(minimal(first, 6, 2))
    assert len(hits) == 2
    cheap = min(hits, key=length)
    assert plan([cheap, later], (6, 7), 2) is None
    assert plan([first, later], (6, 7), 2) == (later, later)
