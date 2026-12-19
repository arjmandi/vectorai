"""Pack exact token histories, keeping independent decision leaves even on duplicate input."""

from dataclasses import dataclass

import numpy as np


def check(ok, why="Invalid causal path"):
    if not ok:
        raise ValueError(why)


@dataclass(frozen=True)
class Forest:
    ids: np.ndarray
    positions: np.ndarray
    parent: np.ndarray
    mask: np.ndarray
    leaves: np.ndarray
    count: int

    def verify(self, expected):
        n = len(self.ids)
        check(n > 0 and n <= self.count == sum(map(len, expected)))
        check(len(self.leaves) == len(expected) == len(set(self.leaves)))
        check(self.mask.dtype == bool and self.mask.shape == (n, n))
        check(self.parent.shape == self.positions.shape == self.ids.shape == (n,))
        check((self.parent >= -1).all() and (self.parent < np.arange(n)).all())
        check(not np.isin(self.leaves, self.parent).any())
        check((self.ids >= 0).all() and self.mask.diagonal().all())
        check(not np.triu(self.mask, 1).any())
        check(np.array_equal(self.mask.sum(1), self.positions + 1))
        for i, k in enumerate(self.parent):
            if k >= 0:
                check(self.positions[k] + 1 == self.positions[i])
                check(np.array_equal(self.mask[i, :i], self.mask[k, :i]))
            else:
                check(self.positions[i] == 0)
        seen = np.zeros(n, bool)
        for i, q in zip(self.leaves, expected, strict=True):
            use = self.mask[i]
            check(np.array_equal(self.ids[use], q))
            check(np.array_equal(self.positions[use], np.arange(len(q))))
            seen |= use
        check(seen.all())
        return self


class Paths:
    def __init__(self):
        self.map = {}
        self.ids = []
        self.parent = []
        self.positions = []
        self.ends = []
        self.count = 0

    def offer(self, v, cap):
        check(len(v) > 0 and cap >= 1)
        n = len(self.ids)
        root = -1
        for first, k in enumerate(v):
            if first == len(v) - 1 or (root, k) not in self.map:
                break
            root = self.map[root, k]
        added = len(v) - first
        if n > 0 and n + added > cap:
            return False
        for j in range(first, len(v)):
            key = root, v[j]
            i = len(self.ids)
            if j < len(v) - 1:
                check(key not in self.map)
                self.map[key] = i
            self.ids.append(int(v[j]))
            self.parent.append(root)
            self.positions.append(j)
            root = i
        self.ends.append(root)
        self.count += len(v)
        return True

    def finish(self, expected):
        n = len(self.ids)
        mask = np.eye(n, dtype=bool)
        for i, k in enumerate(self.parent):
            if k >= 0:
                mask[i, :i] = mask[k, :i]
        return Forest(
            np.asarray(self.ids, "i"),
            np.asarray(self.positions, "i"),
            np.asarray(self.parent, "i"),
            mask,
            np.asarray(self.ends, "i"),
            self.count,
        ).verify(expected)


def blocks(rows, cap):
    start = 0
    tree = Paths()
    for i, r in enumerate(rows):
        if not tree.offer(r, cap):
            yield start, tree.finish(rows[start:i])
            start = i
            tree = Paths()
            check(tree.offer(r, cap))
    if tree.count:
        yield start, tree.finish(rows[start:])


def pad(rows, cap):
    """Yield groups preserving order. This reference does no common-prefix reuse."""
    start = width = 0
    for i, q in enumerate(rows):
        check(len(q) > 0 and cap >= 1)
        m = max(width, len(q))
        if i > start and m * (i - start + 1) > cap:
            yield start, rows[start:i]
            width = 0
            start = i
        width = max(width, len(q))
    if start < len(rows):
        yield start, rows[start:]
