from types import SimpleNamespace

import numpy as np
import pytest

from src.gardenia import Cells
from src.guten import Shelf


def test_nested_addresses_and_no_cross():
    s = Shelf.build(["a b c d e f g h i j", "k l m n o p", "q r s"])
    g = SimpleNamespace(bounds=np.array([0, 2, 5, 11, 19]))
    a = Cells.make(s, g, 3, 4)
    check = a.limits
    assert np.all(np.diff(check) <= 4)
    assert set(s.ptr) <= set(check)
    for i in range(s.n):
        for j in range(i + 1, s.n + 1):
            left, r = a.locate([[i, j]])[0]
            assert check[left] <= i < check[left + 1] and check[r - 1] < j <= check[r]


def test_downward_closure():
    cells = Cells(np.arange(0, 51, 5), np.array([0] * 3 + [1] * 5 + [2] * 2))
    hits = cells.active([[10, 14], [16, 23]], 1)
    assert list(hits) == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        cells.active([[10, 16]])
    pairs = cells.intervals(np.array([1, 2, 3, 4, 6, 7, 8, 9]), 5, 17)
    key = set(map(tuple, pairs))
    assert (2, 4) not in key and (4, 7) not in key and (3, 5) in key
    for a, b in key:
        assert all((u, v) in key for u in range(a, b) for v in range(u + 1, b + 1))
    assert cells.intervals(hits, 3, 3).shape == (0, 2)
