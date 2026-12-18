from itertools import product

import numpy as np
import pytest

from src.caraway_scope import CUT, END, ORIGINAL
from src.fennel import covered
from src.native import extension
from src.oregano_place import Page, audit, join, pack, pin


def test_all_rooms_and_obligations_against_exact_sets():
    rng = np.random.default_rng(1285)
    for n in range(1, 10):
        for _trial in range(8):
            cuts = np.r_[0, np.cumsum(rng.integers(1, 4, n))]
            weights = rng.choice([0.0, 0.0, 1.0, 2.0, 3.0], size=n)
            planner = extension("oregano_place").Planner(cuts.tolist())
            states = []
            for v in product([0, 1], repeat=n):
                runs = join(
                    [(a, b) for a, b, yes in zip(cuts[:-1], cuts[1:], v, strict=True) if yes]
                )
                states.append((runs, sum(b - a for a, b in runs), weights @ v))
            valid = [r for r, lng, _ in states if len(r) <= 3]
            room = valid[int(rng.integers(len(valid)))]
            possible = [w for w in valid if covered(room, w)]
            fixed = possible[int(rng.integers(len(possible)))]
            limit = int(rng.integers(1, 4))
            feasible = [
                q
                for q in states
                if len(q[0]) <= limit and covered(q[0], fixed) and covered(room, q[0])
            ]
            widths = [1, 4, int(cuts[-1])]
            for b in widths:
                vals = [t for _, cost, t in feasible if cost <= b]
                if not vals:
                    with pytest.raises(ValueError):
                        planner.solve(weights, fixed, room, [b], limit)
                    continue
                (r,), (v,) = planner.solve(weights, fixed, room, [b], limit)
                assert v == max(vals) and covered(r, fixed) and covered(room, r) and len(r) <= limit
                assert (r, sum(y - x for x, y in r), v) in feasible


def test_nesting_and_scope_for_each_starting_width():
    rng = np.random.default_rng(2727)
    for i in range(18):
        bits = np.zeros(390, "u1")
        bits[29::30] |= END
        bits[i + 32 :: 100] |= ORIGINAL
        bits[i] = CUT
        ids = np.cumsum(np.r_[0, (bits[:-1] & CUT) == 0])
        page = Page(bits, "wide")
        unit = ((35, 39), (194, 196), (305, 307))
        if i == 0:
            assert pin(page.scope, ((35, 39), (234, 236), (355, 357))) == []
        locked = pin(page.scope, unit)
        assert locked and not pin(page.scope, unit, limit=1)
        w = page.compress(rng.random(len(bits)))
        paths, bounds = page.solve(w, locked, 3)
        v = pack(paths)
        words, _, _ = audit(
            v, ids, page.scope, np.array([True, True, True, False]), [(locked, np.arange(4))]
        )
        assert (words <= [48, 112, 224]).all()
        assert np.all(np.diff(bounds) >= 0)
        assert all(covered(s, locked) for p in paths for s in p)


def test_pinning_connects_cheap_gaps_and_abstains_when_too_wide():
    bits = np.full(400, END, dtype="u1")
    page = Page(bits, "wide")
    assert pin(page.scope, [(1, 3), (15, 17)]) == [(1, 17)]
    assert pin(page.scope, [(1, 3), (15, 17), (25, 26), (70, 75)]) == [(1, 3), (15, 26), (70, 75)]
    assert pin(page.scope, [(1, 34), (81, 100)]) == []
    with pytest.raises(ValueError):
        page.solver.solve(np.ones(400), [(1, 2)], [(3, 4)], [50], 3)
