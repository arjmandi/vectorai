from itertools import product

import numpy as np
import pytest

from src.two_coordinates import (
    Surface,
    block,
    carry,
    common,
    evaluate,
    forced,
    interval,
    largest_overlap,
    merge,
    substring,
    visible,
)


@pytest.mark.parametrize("n", range(1, 150))
def test_adaptive_dyadic(n):
    k = (n - 1).bit_length()
    depth = [forced(i, n) for i in range(n)]
    assert sum(2**-d for d in depth) == 1
    assert sum(depth) == n * k - ((1 << k) - n)
    for i, d in enumerate(depth):
        assert block(i, n, d) == (i, i + 1)
        if d > 0:
            assert block(i, n, d - 1) != (i, i + 1)
    for z in range(k + 3):
        m = 1 << z
        available = {}
        for i in range(n):
            available.setdefault(i * m // n, []).append(i)
        for i in range(n):
            want = available[i * m // n]
            assert block(i, n, z) == (min(want), max(want) + 1)
        for i in range(0, n, 7):
            for j in range(i + 1, n + 1, 5):
                left, right = interval(i, j, n, z)
                x, y = interval(i, j, n, z + 1)
                assert 0 <= left <= x <= i < j <= y <= right <= n
                assert right - left - (j - i) <= 2 * ((n + m - 1) // m - 1)
                if z >= k:
                    assert (left, right) == (i, j)


@pytest.mark.parametrize("seed", range(100))
def test_intersections(seed):
    rng = np.random.default_rng(seed)
    n = 75
    x, y = [], []
    for array in (x, y):
        for _ in range(rng.integers(1, 12)):
            a = int(rng.integers(n))
            b = int(rng.integers(a + 1, n + 1))
            array.append((a, b))
    p = {i for a, b in x for i in range(a, b)}
    q = {i for a, b in y for i in range(a, b)}
    assert common(merge(x), merge(y)) == len(p & q)
    stats = evaluate({"book": x, "extra": [(1, 4)]}, {"book": y})
    assert stats["extra"] == len(p - q) + 3
    assert stats["missing"] == len(q - p)
    assert stats["f1"] == 2 * len(p & q) / (len(p) + len(q) + 3)


def test_alignment():
    source = Surface.from_lines(["P a", "pe r", "s.", "P a pe r"])
    target = Surface.from_lines(["Pa", "", "p", "e r s", ".", "Paper", ""])
    assert carry(source, target, 1) == (2, 5)
    assert target.enclosing((2, 5)) == (2, 6)
    assert target.enclosing((0, 2)) == (0, 2)
    assert substring(target, "Paper") == (0, 5)
    assert carry(source, target, 3) == (7, 12)
    assert substring(target, "Paper", True) is None
    assert largest_overlap(target, "Paper") == (7, 12)
    assert substring(target, "absent") is None
    assert visible("now here") == visible("nowhere")
    with pytest.raises(ValueError):
        carry(source, Surface.from_lines(["Papers, Paper"]), 1)
    with pytest.raises(ValueError):
        target.locate(1)
    with pytest.raises(ValueError):
        interval(5, 5, 6, 8)
    with pytest.raises(ValueError):
        evaluate({}, {})
    for a, b in product(range(len(target.compact) + 1), repeat=2):
        if a >= b:
            continue
        i, j = target.enclosing((a, b))
        assert i == max(k for k in target.boundaries if k <= a)
        assert j == min(k for k in target.boundaries if k >= b)
