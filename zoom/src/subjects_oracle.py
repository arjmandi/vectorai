"""Minimum allowance for a subsequence of claims under a greedy display rule."""

import numpy as np


def requirement(words, hits, active, cap=1024):
    """Inputs are in decreasing priority. Costs > cap are clamped at cap+1."""
    if (
        words.ndim != 2
        or words.shape != hits.shape
        or words.shape != active.shape
        or min(words.shape) < 1
        or active.dtype != bool
        or hits.dtype.kind not in "ui"
        or words.dtype.kind not in "ui"
        or words.min() < 1
        or words.max() > 10**8
        or hits.min() < 0
        or hits.max() >= 16
        or type(cap) is not int
        or not (0 <= cap <= 10**8)
    ):
        raise ValueError("Check ordered masks, prices and evidence")
    n, m = words.shape
    need = np.full((n, 16), cap + 1, dtype="i")
    need[:, 0] = 0
    target = np.arange(16, dtype="i")
    row = np.arange(n)[:, None]
    for j in range(m - 1, -1, -1):
        w = words[:, j, None].astype("i")
        wanted = target & ~hits[:, j, None].astype("i")
        if np.any(hits[:, j]):
            buy = w + need[row, wanted]
        else:
            buy = w + need
        # A skip is feasible exactly when the least successful suffix budget
        # would have been too low to admit the current paragraph.
        updated = np.where(need < w, need, buy)
        need = np.where(active[:, j, None], np.minimum(cap + 1, updated), need)
    return need


def best(first, second=None, cap=1024):
    if (
        first.ndim != 2
        or first.shape[1] != 16
        or not len(first)
        or first.dtype.kind != "i"
        or not (0 <= cap <= 10**8)
        or np.any(first[:, 0])
        or first.min() < 0
        or first.max() > cap + 1
    ):
        raise ValueError("Check allowance table")
    mask = np.arange(16)
    if second is None:
        return np.max((first <= cap) * np.bitwise_count(mask), axis=1)
    if (
        second.shape != first.shape
        or second.dtype.kind != "i"
        or np.any(second[:, 0])
        or second.min() < 0
        or second.max() > cap + 1
    ):
        raise ValueError("Check complementary allowance")
    union = mask[:, None] | mask[None, :]
    return np.max(
        (first.astype("i8")[:, :, None] + second[:, None, :] <= cap) * np.bitwise_count(union),
        axis=(1, 2),
    )
