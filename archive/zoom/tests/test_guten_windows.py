import itertools

import numpy as np
import pytest

from src.guten_windows import QUANTUM, fixed, solve


def all_plans(atoms, weight, n, widths, step):
    def score(i, start):
        return sum(
            m
            for (a, b), m in zip(atoms, weight, strict=True)
            if start <= a and b <= start + widths[i]
        )

    free = []
    order = []
    for i, w in enumerate(widths):
        v = list(range(0, n - w + 1, step))
        free.append(max(v, key=lambda x: score(i, x)))
        order.append(v)

    def compatible(t):
        return all(
            t[k + 1] <= t[k] and t[k] + widths[k] <= t[k + 1] + widths[k + 1]
            for k in range(len(t) - 1)
        )

    def total(v):
        return sum(score(j, t) for j, t in enumerate(v))

    best = tuple(
        reversed(
            max(
                (t for t in itertools.product(*order[::-1]) if compatible(t[::-1])),
                key=lambda r: total(r[::-1]),
            )
        )
    )
    grow = [free[0]]
    for i in range(1, len(widths)):
        opts = (t for t in order[i] if t <= grow[-1] and grow[-1] + widths[i - 1] <= t + widths[i])
        grow.append(max(opts, key=lambda x, j=i: score(j, x)))
    shrink = [free[-1]]
    for i in range(len(widths) - 2, -1, -1):
        opts = (
            t for t in order[i] if shrink[0] <= t and t + widths[i] <= shrink[0] + widths[i + 1]
        )
        shrink.insert(0, max(opts, key=lambda x, j=i: score(j, x)))
    result = np.array([best, free, grow, shrink])
    return result, np.array([[score(i, x) for i, x in enumerate(z)] for z in result])


@pytest.mark.parametrize("step", [1, 2, 4, 8])
def test_exhaustive(step):
    rng = np.random.default_rng(59 + step)
    for _ in range(125):
        size = int(rng.integers(3, 10))
        n = size * step + int(rng.integers(step))
        levels = int(rng.integers(1, 4))
        widths = sorted(rng.choice(np.arange(1, size + 1), size=levels, replace=False) * step)
        spans = []
        for _ in range(rng.integers(14)):
            a = int(rng.integers(n))
            spans.append((a, int(rng.integers(a + 1, n + 1))))
        prices = rng.integers(7, size=len(spans)).tolist()
        s = solve(spans, prices, n, widths, step=step)
        d = solve(spans, prices, n, widths, step=step, sparse=False)
        x, y = all_plans(spans, prices, n, widths, step)
        for t in (s, d):
            np.testing.assert_array_equal(t.start, x)
            np.testing.assert_array_equal(t.gain, y)
        assert np.all(s.work <= 2 * len(prices) + 1) and np.all(s.work <= d.work)


@pytest.mark.parametrize("m", [0, 1, 7, 32, 151, 714])
def test_book(m):
    rng = np.random.default_rng(m)
    for _ in range(20):
        n = int(rng.integers(224, 15000))
        a = rng.integers(0, n, size=m)
        b = np.minimum(a + rng.integers(1, 260, size=m), n)
        spans = np.column_stack([a, b])
        weights = rng.integers(8, size=m)
        target = 0
        for h in (16, 4, 1):
            s = solve(spans, weights, n, step=h)
            d = solve(spans, weights, n, step=h, sparse=False)
            np.testing.assert_array_equal(s.start, d.start)
            np.testing.assert_array_equal(s.gain, d.gain)
            assert target <= s.total()[0] <= s.total()[1]
            target = s.total()[0]


def test_empty_and_precision():
    assert not solve([], [], 245).start.any()
    w = np.array([0.25, 0.25, 0.5])
    assert fixed(w).sum() == QUANTUM
    for v in ([1.0, np.nan], [-1.0], [1 << 50]):
        with pytest.raises(ValueError):
            fixed(v)


@pytest.mark.parametrize(
    "span,weight,w,h",
    [
        ([[-1, 4]], [1], [2], 1),
        ([[0, 19]], [1], [2], 1),
        ([[1, 1]], [1], [2], 1),
        ([[0, 1]], [-2], [2], 1),
        ([[0, 1]], [], [2], 1),
        ([[0, 1]], [1], [2, 2], 1),
        ([[0, 1]], [1], [4, 2], 1),
        ([[0, 1]], [1], [], 1),
        ([[0, 1]], [1], [1], 0),
        ([[0, 1]], [1], [2], 4),
        ([[0, 3]], [1 << 53], [4], 1),
        ([[0, 1]], [1.5], [2], 1),
        ([[0, 1 << 34]], [1], [2], 1),
    ],
)
def test_bad(span, weight, w, h):
    with pytest.raises(ValueError):
        solve(span, weight, 17, w, h)
