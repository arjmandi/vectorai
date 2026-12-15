from functools import lru_cache

import numpy as np
import pytest
from rapidfuzz.distance import LCSseq

from src.quotation_flow import Layout, Process, combine, intervals, totals
from src.quotation_order import contiguous, greedy, ordered, search, validate
from src.subview import Pieces


def display(sizes):
    return np.arange(sum(sizes)) + np.repeat(np.arange(len(sizes)), sizes)


def toy(x, y):
    info = Layout.build(2 * np.arange(len(x)), np.ones(len(x), int), 1)
    exact = info.exact(list(map(ord, x)), list(map(ord, y)))
    field = exact[intervals(len(x))]
    model = Process.from_grid(field)
    return exact, field, model.capture(info.share)


def test_no_general_inverse():
    first, a, est = toy("abc", "cab")
    other, b, same = toy("abc", "acb")
    assert np.array_equal(a, b) and np.array_equal(est, same)
    assert first[5] == 1 and other[5] == est[5] == 2
    assert first[5] + first[6] < first[4] + first[7]
    left, x, f = toy("abc", "bcab")
    right, y, g = toy("abc", "bacb")
    assert np.array_equal(x, y) and np.array_equal(f, g)
    assert f[5] == left[5] == 1 and right[5] == 2


@pytest.mark.parametrize("seed", range(124))
def test_exact_bitset_and_path_interpolation(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 9)
    sizes = rng.integers(1, 12, n)
    width = int(rng.integers(1, 13))
    counts = rng.integers(0, 4, sum(sizes))
    if seed % 15 == 0:
        counts[:] = 0
    q = Layout.build(display(sizes), counts, width)
    tokens = rng.integers(-2, 6, int(counts.sum()))
    y = rng.integers(-2, 6, int(rng.choice([0, 5, 21, 63, 64, 65, 123, 128, 129, 520])))
    exact = q.exact(tokens, y)
    index = np.repeat(q.owners, counts)
    for m in range(1 << n):
        # Map to nonnegative IDs for this comparator. np.int64(-1) and
        # np.int64(-2) have the same object hash in its sequence adapter.
        assert exact[m] == LCSseq.similarity(tokens[(m & (1 << index)) > 0] + 2, y + 2)
    parts = np.add.reduceat(counts, np.arange(0, len(counts), width))
    answer = Pieces.from_terms(tokens, y, parts)
    gr = answer.responses()
    process = Process.from_grid(gr)
    seen = process.capture(q.share)
    assert np.isclose(exact[-1], seen[-1])
    assert np.allclose(q.interpolate(gr), seen[intervals(n)])
    for i in range(n):
        pos = np.arange(1 << n)
        # Monotone, and diminishing returns under adding any other element.
        delta = seen[pos | 1 << i] - seen
        assert delta.min() > -1.0e-10
        for j in range(n):
            assert (delta + 1.0e-10 >= delta[pos | 1 << j]).all()
    for m in range(min(1 << n, 30)):
        z = q.share @ ((m & (1 << np.arange(n))) > 0)
        got, d = process.visit(np.clip(z, 0, 1))
        assert np.isclose(got, seen[m])
        assert min(d) >= 0
    exposure = rng.uniform(0.1, 0.9, len(parts))
    _, d = process.visit(exposure)
    test = rng.normal(size=len(parts))
    step = 1.0e-5
    finite = (
        process.visit(exposure + step * test)[0] - process.visit(exposure - step * test)[0]
    ) / (2 * step)
    assert np.isclose(finite, d @ test, atol=1.0e-8)


def trial(cost, cap, value, inside):
    allowed = set(np.unique(intervals(len(cost)))) if inside else set(range(len(value)))
    allowed.add(0)
    size = totals(cost)

    @lru_cache(None)
    def f(m, t):
        if t == 0:
            return value[m]
        return value[m] + max(
            f(k, t - 1) for k in allowed if (k & m) == k and size[k] <= cap[t - 1]
        )

    return f(len(size) - 1, len(cap) - 1)


@pytest.mark.parametrize("seed", range(121))
def test_search_vs_complete_lattice(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 8))
    cost = rng.integers(1, 12, n)
    cap = np.sort(np.r_[rng.integers(0, cost.sum() + 1, 4), cost.sum()])
    levels = rng.integers(0, 15, 2**n)
    for j in range(n):
        a = np.arange(1 << n)
        levels[a] = np.maximum(levels, levels[a & ~(1 << j)])
    levels[0] = 0
    val = search(cost, cap, levels)
    assert np.array_equal(ordered(cost, cap, val.order), val.masks)
    assert trial(cost, cap, levels, False) == val.value
    assert np.array_equal(val.envelope, [max(levels[totals(cost) <= t]) for t in cap])
    v = rng.integers(-9, 9, 2**n)
    v[0] = 0
    for target in (levels, v):
        masks, score = contiguous(cost, cap, target[intervals(n)])
        assert score == trial(cost, cap, target, True)
        assert score == target[masks].sum()
    assert levels[ordered(cost, cap, greedy(cost, levels))].sum() <= val.value


def test_sixteen_cases():
    c = np.arange(1, 17)
    caps = np.arange(8, c.sum() + 8, 8)
    y = totals(c.astype(float))
    z = search(c, caps, np.stack([y, y]))
    assert np.array_equal(z.envelope[0], caps)
    assert np.array_equal(z.masks[0], z.masks[1])
    p = Layout.build(display(c), np.ones(c.sum(), int))
    y = p.exact(np.arange(c.sum()), np.arange(c.sum()))
    assert np.array_equal(y, totals(c))
    assert np.array_equal(combine([1, 4, 5], [2.0, 3.0, 1.0], 3), [0, 3, 0, 3, 4, 6, 4, 6])
    with pytest.raises(ValueError):
        Layout.build(display([1] * 17), np.ones(17, int))
    with pytest.raises(ValueError):
        Process.from_grid([[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        combine([5], [1.0], 2)
    with pytest.raises(ValueError):
        search(c, [1, 5, 100], totals(c))
    with pytest.raises(ArithmeticError):
        validate([8, 8], [8, 8, 16], np.array([1, 2, 3]))
