import numpy as np
import pytest

from experiments.larch_data import check_data, groups


def test_disjoint_books():
    held = []
    for i, (inside, outside) in enumerate(groups()):
        assert len(inside) == 18 and len(outside) == 6
        assert sorted(inside + outside) == list(range(24))
        assert all(j % 4 == i for j in outside)
        held += outside
    assert sorted(held) == list(range(24))


def test_held_inventories():
    x = np.arange(24)
    d = dict(
        book=x,
        fold=x % 4,
        initial=np.zeros((24, 2, 30, 32)),
        reply=np.ones((24, 2, 30, 32)),
        hits=np.zeros((24, 2, 30, 33, 3), bool),
        bill=np.ones((24, 30, 32), "i4"),
    )
    check_data(d)
    d["hits"][7, 1, 1, 4, 0] = True
    with pytest.raises((ValueError, AssertionError, ArithmeticError)):
        check_data(d)
