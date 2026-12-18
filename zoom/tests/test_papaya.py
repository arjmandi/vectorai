import numpy as np
import pytest

from src.papaya import allocate, prefixes, verify


def test_causal_allocation():
    rng = np.random.default_rng(515)
    for n in (1, 7, 128):
        order = rng.permutation(n)
        depth = rng.integers(1, 9, n, dtype="u1")
        budgets = np.arange(n * 8 + 1)
        pay = allocate(order, depth, budgets)
        assert np.all(np.diff(pay.astype(int), axis=0) >= 0)
        for k, r in zip(budgets, pay, strict=True):
            verify(order, depth, k, r)
    with pytest.raises(ValueError):
        allocate(np.zeros(7, "i"), np.ones(7, "u1"), np.array([3]))


def test_interrupt():
    traces = np.array([0x27, 0x138], "u4")
    mask = np.array([66, 133], "u1")
    raw = np.zeros((2, 8, 7))
    seq = np.tile(np.arange(8), (2, 1))
    raw[0, 0, 2] = 100
    raw[1, 2, 2] = 10
    win, bill = prefixes(np.zeros((2, 8)), seq, (0, 0, 0), traces, mask, raw, np.ones((2, 8, 2)))
    assert win[0].tolist() == [6] + [1] * 7
    assert win[1].tolist() == [7] + [2] * 7
    assert bill[1, :, 0].tolist() == [1, 2] + [3] * 6
