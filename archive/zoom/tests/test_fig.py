from itertools import product

import numpy as np

from src.fig import price


def test_two_alternatives_cannot_both_be_taken():
    a = np.array([[1.0, -1.0, 1.0, 0.0], [0.3, 1.0, 0.3, 0.0]])
    out, _, _ = price(np.array([0, 0]), a, np.array([0.6, 0.0, 0.6, 0.0]))
    assert out["feasible"] == 0 and 0 < out["lp"] <= 1
    out, _, _ = price(np.array([0, 1]), a, np.array([0.6, 0.0, 0.6, 0.0]))
    assert out["minimum"] == 2


def test_price_against_exact_tiny_assignments():
    rng = np.random.default_rng(3116)
    for n in range(1, 6):
        w = np.repeat(np.arange(n), 2)
        for _ in range(6):
            g = rng.integers(-2, 5, (2 * n, 4)) / 4
            floor = rng.integers(-1, 7, 4) / 4
            actual, idx, _ = price(w, g, floor)
            best = n + 1
            for z in product((-1, 0, 1), repeat=n):
                j = [2 * i + t for i, t in enumerate(z) if t >= 0]
                if (g[j].sum(0) >= floor).all():
                    best = min(best, len(j))
            assert actual["feasible"] == (best <= n)
            if best <= n:
                assert actual["minimum"] == best and actual["bound"] <= best + 1e-8
                assert (g[idx].sum(0) >= floor).all()
