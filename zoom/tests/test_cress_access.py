import numpy as np
import pytest

from src.cress_access import Archive


def test_reveal_all_duplicates_but_never_bill_two_requests_as_one():
    g = np.array([1, 0, 0, 1, 2])
    z = np.arange(10).reshape(5, 2)
    a = Archive(g, z, np.array([[6], [4], [4], [6], [1]]))
    p = a.account()
    q = a.account()
    np.testing.assert_array_equal(p.buy(0).post, z[1:3])
    assert p.order == [0] and p.outputs == 4
    for j in (0, -1, 3):
        with pytest.raises(ValueError):
            p.buy(j)
    assert q.order == [] and q.outputs == 0
    q.buy(0)
    q.buy(1)
    assert q.outputs == 10 and p.outputs == 4
    np.testing.assert_array_equal(p.seen, [1, 0, 0])
