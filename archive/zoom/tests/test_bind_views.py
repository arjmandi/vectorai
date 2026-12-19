from fractions import Fraction

import numpy as np
import pytest

from src.bind_views import BUDGETS, FEES, POLICIES, evaluate, lost, ranking


@pytest.mark.parametrize("seed", range(6))
def test_views(seed):
    rng = np.random.default_rng(seed)
    n = 3000
    j = rng.integers(0, n - 116, size=160)
    s = np.column_stack([j, j + rng.integers(1, 111, len(j))])
    s[15:30] = s[:15]
    w = rng.integers(1, 10000000, len(s))
    for h in FEES:
        screens, gains, bound, counts, _ = evaluate(n, s, w, h, inspect=True)
        assert np.all(gains <= bound)
        assert counts["states"] == (counts["cells"] + 1) * (max(BUDGETS) + 1)
        for k, r in enumerate(POLICIES):
            old = set()
            for a, x in enumerate(screens[3 * k : 3 * k + 3]):
                seen = {i for u, v in x for i in range(u, v)}
                assert old <= seen or r == "independent"
                assert gains[k, a] == sum(
                    y for (u, v), y in zip(s, w, strict=True) if set(range(u, v)) <= seen
                )
                old = seen
        for mode in ("mass", "density"):
            combined = {}
            for (a, b), m in zip(s.tolist(), w.tolist(), strict=True):
                key = a, b + h
                combined[key] = combined.get(key, 0) + m
            expected = sorted(
                combined,
                key=lambda t: (-Fraction(combined[t], 1 if mode == "mass" else t[1] - t[0]), t),
            )
            assert expected == ranking(s, w, h, mode)


def test_overlaps():
    assert lost([(1, 8), (10, 15)], [(3, 6), (7, 12)]) == 6
    assert lost([], []) == 0
    assert lost([(0, 3)], []) == 3
