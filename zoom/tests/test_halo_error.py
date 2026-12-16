import numpy as np
import pytest

from src.halo_error import spans


def test_disjoint_and_shared():
    a = np.array([[1, 4], [0, 2], [8, 9], [3, 4]])
    b = np.array([[0, 5], [2, 4], [9, 10], [3, 4]])
    x = spans(a, a, b)
    np.testing.assert_array_equal(x[:, 3], [[0, 5], [0, 4], [8, 10], [3, 4]])
    np.testing.assert_array_equal(x[:, 4], a)
    y = spans(b, a, a)
    np.testing.assert_array_equal(y[:, 4], [[1, 4], [2, 4], [9, 10], [3, 4]])


@pytest.mark.parametrize("bad", [[1, 1], [1, 0], [-1, 0], [1.0, 2.0]])
def test_bad_proposal(bad):
    a = np.array([[1, 4]])
    with pytest.raises(ValueError):
        spans(a, np.array([bad]), a)
