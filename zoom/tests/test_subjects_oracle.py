from itertools import combinations

import numpy as np
import pytest

from src.subjects_oracle import best, requirement


def pack(w, h, indices, cap):
    bits = 0
    rest = cap
    for i in indices:
        if w[i] <= rest:
            bits |= int(h[i])
            rest -= int(w[i])
    return bits, cap - rest


@pytest.mark.parametrize("cap", [0, 1, 3, 7, 10, 20, 45])
@pytest.mark.parametrize("size", [1, 2, 3, 6, 8])
def test_inverse(cap, size):
    rng = np.random.default_rng(cap * 73 + size)
    w = rng.integers(1, 13, size=(13, size))
    bits = rng.integers(0, 16, size=(13, size))
    active = rng.random(w.shape) < 0.5
    a = requirement(w, bits, active, cap)
    b = requirement(w, bits, ~active, cap)
    opt = best(a, b, cap)
    half = best(a, cap=cap)
    target = np.arange(16)
    for row, (cost, label, mask) in enumerate(zip(w, bits, active, strict=True)):
        ix, jx = np.flatnonzero(mask), np.flatnonzero(~mask)
        f = [pack(cost, label, ix, d)[0] for d in range(cap + 1)]
        g = [pack(cost, label, jx, d)[0] for d in range(cap + 1)]
        possible = np.full(16, cap + 1)
        for t, got in enumerate(f):
            possible[(target & got == target) & (possible > t)] = t
        np.testing.assert_array_equal(possible, a[row])
        high = max(
            (x | y).bit_count() for i, x in enumerate(f) for j, y in enumerate(g) if i + j <= cap
        )
        assert high == opt[row]
        assert max(x.bit_count() for x in f) == half[row]
        for first in combinations(range(size), len(ix)):
            flag = np.zeros(size, bool)
            flag[list(first)] = 1
            mixed = np.zeros(size, int)
            mixed[flag] = ix
            mixed[~flag] = jx
            hit, spent = pack(cost, label, mixed, cap)
            assert hit.bit_count() <= high
            # Reconstruct the mask exactly by splitting the actual bill.
            tag = 1 << np.arange(size)
            sel, _ = pack(cost, tag, mixed, cap)
            x = sum(cost[i] for i in ix if int(tag[i]) & sel)
            left, _ = pack(cost, tag, ix, x)
            right, _ = pack(cost, tag, jx, spent - x)
            assert left | right == sel


def test_less_can_be_more():
    a = requirement(np.array([[6, 5]]), np.array([[0, 1]]), np.ones((1, 2), bool), 10)
    assert a[0, 1] == 5
    assert pack([6, 5], [0, 1], [0, 1], 10)[0] == 0
    assert pack([6, 5], [0, 1], [0, 1], 5)[0] == 1


def test_invalid():
    with pytest.raises(ValueError):
        requirement(np.ones((2, 2), int), np.full((2, 2), 16), np.ones((2, 2), bool))
    with pytest.raises(ValueError):
        best(np.zeros((1, 14), int))
