from itertools import product
from math import comb

import numpy as np
import pytest

from src.mulberry import Page


def brute(p, limit, u, v, shown):
    out = np.zeros((2, 7))

    def visit(items, after, weight):
        ok = not items or p.witness(items, limit)
        if not ok:
            return
        many = sum(all(a <= x < y <= b for x, y in items) for a, b in p.windows)
        out[0, len(items)] += weight
        out[1, len(items)] += weight * many
        if len(items) < 6:
            for a in range(after, len(shown)):
                for b in range(a + 1, len(shown) + 1):
                    if shown[a:b].all():
                        visit((*items, (a, b)), b, weight * u[a] * v[b - 1])

    visit((), 0, 1.0)
    return out


def test_all_small_lengths_and_masks_with_repeated_and_crossing_windows():
    windows = ((0, 3), (1, 4), (1, 3), (0, 3), (2, 4))
    n = 4
    for code in product(range(3), repeat=n):
        costs = np.array(code)
        ids = np.array([0, 2, 2 if costs[1] == 2 else 3, 6])
        p = Page(ids, costs, windows)
        one = np.ones(n)
        for limit in (1, 3, 7):
            m, a, b = p.count(limit)
            assert m == 2
            assert np.array_equal([a, b], brute(p, limit, one, one, np.ones(n, bool)))
            p.verify_single(limit)
        u = np.array([1.3, 1e-12, 3, 4])
        v = np.array([0.0, 2.1, 3.8, 0.3])
        for bits in product([True, False], repeat=n):
            shown = np.array(bits)
            law = p.field.mass(3, u, v, shown)
            assert np.allclose(law, brute(p, 3, u, v, shown), rtol=1.0e-13, atol=1.0e-21)


def test_empty_page_and_long_seam():
    p = Page(np.empty(0, int), np.empty(0, int), ())
    assert p.count(30) == (0, (1, 0, 0, 0, 0, 0, 0), (0,) * 7)
    p = Page(np.arange(5), np.array([1, 1, 1, 1, 1]), ((0, 3), (2, 5)))
    assert not p.witness(((0, 1), (4, 5)), 30)
    assert p.witness(((0, 2), (2, 3)), 30)
    assert not p.witness(((0, 3), (2, 3)), 30)
    assert not p.witness(((0, 3),), 2)
    assert p.verify_single(30) == (11, 12)
    p = Page(np.arange(6), np.array([1, 0, 0, 1, 1, 1]), ((0, 6),))
    assert p.witness(((0, 4),), 2)
    assert not p.witness(((0, 3),), 2)
    x = p.field.mass(2, np.ones(6), np.ones(6), [1, 0, 1, 1, 1, 1])
    assert x[0, 1] == 6
    with pytest.raises(ValueError):
        Page(np.arange(2), np.array([180, 180]), ((0, 2),))


def test_exact_order_six_beyond_uint64_and_repetition_invariance():
    n = 256
    p = Page(np.arange(n), np.ones(n, int), ((0, n),) * 16)
    m, a, b = p.count(256)
    assert m == 1
    assert a == tuple(comb(n + k, 2 * k) for k in range(7))
    assert b == tuple(16 * v for v in a)
    assert a[-1] > 2**64
    p.verify_single(256)


def test_expiring_a_strong_start_cannot_erase_the_weaker_tail():
    n = 7
    p = Page(np.arange(n), np.ones(n, int), ((0, 6), (0, 5), (2, n)))
    u = np.array([1e45, 1e-12, 1.0, 1.0, 1.0, 1.0, 1.0])
    v = np.array([0.0, 0.0, 1.0, 2.0, 1.0, 1.0, 2.0])
    mask = np.ones(n, bool)
    got = p.field.mass(2, u, v, mask)
    assert np.allclose(got, brute(p, 2, u, v, mask), rtol=1e-14)


def test_fennel_and_mulberry_bind_distinct_page_types():
    from src.native import extension

    lists = extension("mulberry").Page
    display = extension("fennel").Page
    assert lists is not display
    assert hasattr(lists, "count") and not hasattr(lists, "fill")
    assert hasattr(display, "fill") and not hasattr(display, "count")
