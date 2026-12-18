"""Exercise prefix endings, repeated requests, multiple roots and uneven padding."""

import numpy as np

from src.petal import blocks
from src.petal_owner import Owner


def test_prefix_ties():
    x = [[1], [1, 2], [1, 2, 3, 4, 5, 6], [1], [2, 3], [1, 2, 9], [1, 2], [3, 4, 5]]
    for last in (False, True):
        for size in (2, 4, 100):
            for _, tree in blocks(x, 100):
                Owner.make(tree, last, size).verify(tree)


def test_random_owners():
    r = np.random.default_rng(5914)
    for _ in range(50):
        x = [r.integers(0, 20, int(r.integers(1, 140))).tolist()]
        for _ in range(8):
            row = x[r.integers(0, len(x))]
            if r.random() < 0.2:
                x.append(row)
            else:
                x.append(
                    row[: int(r.integers(0, len(row) + 1))]
                    + r.integers(0, 5, int(r.integers(1, 36))).tolist()
                )
        for _, tree in blocks(x, 320):
            for last in (True, False):
                for size in (0, 32):
                    d = Owner.make(tree, last, size).verify(tree)
                    assert 1 <= len(d.strips) <= 2
                    assert sum(t.queries.size for t in d.strips) >= len(tree.ids)
                    assert sum(t.keys.size for t in d.strips) >= tree.count
                    assert all(t.products >= t.queries.size for t in d.strips)
