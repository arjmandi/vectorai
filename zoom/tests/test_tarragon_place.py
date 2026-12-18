from collections import defaultdict

import numpy as np

from src.caraway_scope import END, WIDE, Scope
from src.native import extension
from src.tarragon_place import CANDIDATE, CASES, DIRECT, KEEP, NAMES, OPTIONS, PAIR, TARGET


def test_catalog_is_paired():
    assert len(set(NAMES)) == len(OPTIONS) == 204 and len(CASES) == 51
    assert CANDIDATE[TARGET] and NAMES[TARGET] == "full_solve_unit_128_joint"
    assert np.array_equal(CANDIDATE, KEEP & ~DIRECT)
    for j, (c, planner) in enumerate(OPTIONS):
        i = PAIR[j]
        if c.direct:
            assert i == -1
        else:
            assert DIRECT[i] and KEEP[i] == KEEP[j]
            assert NAMES[i] == NAMES[j].replace("_solve_", "_one_")
        assert KEEP[j] == (planner != "free")


def test_mass_and_caps_are_in_source_coordinates():
    rng = np.random.default_rng(8149)
    bits = np.zeros(360, "i")
    bits[9::10] = END
    bits[8::30] |= WIDE
    g = Scope.make(bits, "wide")
    for n in (0, 10, 140, 600):
        z = rng.integers(0, 359, size=(n, 2))
        z.sort(1)
        z[:, 1] += 1
        v = rng.integers(0, 5, n)
        scores = defaultdict(float)
        for t, (a, b) in zip(v, z, strict=True):
            left, right = g.close(a, b)
            if right - left <= 224 and t:
                scores[left, right] += t
        pool = extension("tarragon_pool").Pool(z, g.left, g.right)
        for cap in (24, 128, 384):
            x, w, total, possible, retained, active = pool.reduce(v, cap)
            expect = sorted(sorted(scores, key=lambda t: (-scores[t], t))[:cap])
            assert x == expect and w == [scores[t] for t in expect]
            assert retained == sum(w) and active == len(scores) and total == v.sum()
            assert possible == sum(scores.values()) and total >= possible >= retained
            for _ in range(10):
                a = rng.integers(0, 359)
                b = min(360, a + rng.integers(1, 225))
                full = sum(y for (i, j), y in scores.items() if a <= i and j <= b)
                kept = sum(y for (i, j), y in zip(x, w, strict=True) if a <= i and j <= b)
                assert 0 <= full - kept <= possible - retained
