from itertools import product

import numpy as np
import pytest

from src.last import CUTS, RULES, Route, cheapest, extend, next_group, quantile


@pytest.mark.parametrize("seed", range(16))
def test_exact_early_stops(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(32, 109)
    x = rng.normal(size=n)
    y = x + rng.normal(scale=0.5, size=n)
    if seed % 3 == 0:
        x, y = np.rint(x), np.rint(y)
    if seed == 1:
        x.fill(0.1)
    if seed == 2:
        y.fill(0.2)
    if seed == 5:
        y = x
    p = Route(x, y)
    for i, rule in enumerate(RULES):
        row = p.needs()[i]
        trials = {0.0, 0.01, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, np.inf}
        for v in row:
            if np.isfinite(v):
                trials.update((v, np.nextafter(v, -np.inf), np.nextafter(v, np.inf)))
        for t in trials:
            if rule == "factor" and t < 1:
                continue
            seen = 0
            protected = ()
            success = []
            for j, k in enumerate(CUTS):
                walk = p.walk(k, rule, t)
                assert seen <= walk.depth <= n
                seen = walk.depth
                ok = walk.order == p.true[:k]
                assert ok == (t >= row[j])
                success.append(ok)
                new = extend(protected, walk.order)
                assert new[: len(protected)] == protected
                assert len(new) == len(set(new)) == k
                protected = new
            assert all(success) == (t >= max(row))
            if all(success):
                assert protected == p.true


def test_unavoidable_batches():
    rng = np.random.default_rng(72)
    for k in range(1, 7):
        for _ in range(20):
            n = int(rng.integers(k + 1, k + 10))
            b = np.sort(rng.integers(-2, 3, n))[::-1].astype(float)
            best = np.sort(rng.integers(-3, 4, k))[::-1].astype(float)
            margin = rng.random() * 4 - 2
            j = next_group(b, best, k, k, margin, 0.0, 1.0)
            # All possible future high scores realize the earliest stop.
            vals = np.r_[best, np.full(n - k, 123.0)]
            hit = next((m for m in range(k, n) if np.sort(vals[:m])[-k] - b[m] > margin), n)
            assert j == hit - k


def test_pooling_changes_answers():
    assert extend((4, 3), (1, 3, 7, 5)) == (4, 3, 1, 7)
    assert quantile(np.arange(19), 0.05) == 18
    assert np.isinf(quantile(np.arange(18), 0.05))
    with pytest.raises(ValueError):
        quantile(np.array([1.0, np.nan]), 0.1)


def test_random_budget_hull():
    rng = np.random.default_rng(745)
    for _ in range(5):
        n = 10
        limits = rng.integers(3, 14, n)
        rank = rng.integers(3, limits + 1)
        options = [
            (int(np.sum(rank <= j)), np.minimum(j, limits).mean())
            for j in range(3, limits.max() + 1)
        ]
        for target in range(n + 1):
            depth, fixed, lower, a, b, prob = cheapest(rank, target, 3, limits)
            assert fixed == pytest.approx(min(y for x, y in options if x >= target))
            assert fixed == pytest.approx(np.minimum(depth, limits).mean())
            assert lower == pytest.approx(
                (1 - prob) * np.minimum(a, limits).mean() + prob * np.minimum(b, limits).mean()
            )
            best = fixed
            for (ix, cx), (iy, cy) in product(options, repeat=2):
                if ix < target < iy:
                    best = min(best, cx + (cy - cx) * (target - ix) / (iy - ix))
            assert lower == pytest.approx(best)
