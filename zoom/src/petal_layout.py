"""Restore contiguous key positions for attention while preserving shared token projections."""

from dataclasses import dataclass

import numpy as np

from .petal import Paths, check


@dataclass(frozen=True)
class Layout:
    paths: np.ndarray
    restore: np.ndarray

    @classmethod
    def make(cls, tree):
        used = tree.mask[tree.leaves]
        n = used.sum(axis=1)
        slots = np.full((len(n), n.max()), -1, dtype="i")
        where, col = np.nonzero(used)
        slots[where, tree.positions[col]] = col
        unique, ids = np.unique(col, return_index=True)
        check(np.array_equal(unique, np.arange(len(tree.ids))))
        check(np.array_equal(slots >= 0, np.arange(int(n.max()))[None, :] < n[:, None]))
        restore = where[ids] * int(n.max()) + tree.positions
        check(np.array_equal(slots.reshape(-1)[restore], unique))
        check(np.all(slots[np.arange(len(n)), n - 1] == tree.leaves))
        slots[slots < 0] = 0
        return cls(slots, restore.astype("i"))


def groups(rows, cap, expanded):
    check(expanded >= 1)
    t = Paths()
    start = longest = 0
    for i, r in enumerate(rows):
        if (i > start and (i + 1 - start) * max(longest, len(r)) > expanded) or not t.offer(r, cap):
            yield start, t.finish(rows[start:i])
            t = Paths()
            check(t.offer(r, cap))
            start = i
            longest = 0
        longest = max(longest, len(r))
    if t.count:
        yield start, t.finish(rows[start:])
