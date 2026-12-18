import numpy as np
import pytest

from src.petal_layout import Layout, groups


@pytest.mark.parametrize("cap,expanded", [(1, 12), (30, 14), (6, 2), (5, 30), (10, 22), (200, 300)])
def test_unique_path_owner(cap, expanded):
    rows = [[4], [4, 2], [4, 2, 8], [4, 2, 8], [2, 4, 9], [7], [4, 2, 8, 7], [7, 2, 8, 5], [7]]
    actual = []
    for j, t in groups(rows, cap, expanded):
        a = Layout.make(t)
        assert j == len(actual)
        for k, r in enumerate(a.paths):
            length = t.positions[t.leaves[k]] + 1
            actual.append(t.ids[r[:length]].tolist())
        assert a.paths.size <= expanded or len(t.leaves) == 1
        assert np.array_equal(a.paths.ravel()[a.restore], np.arange(len(t.ids)))
    assert rows == actual
