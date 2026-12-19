import numpy as np
import pytest

from src.book_roots_check import certificate, value


def identity(n):
    return np.tile(np.arange(n)[:, None], (1, 4))


def test_guard():
    x = np.linspace(-2.95, 2.95, 100000)
    assert np.abs(np.tanh(x) - value(x)).max() < 1e-13


def test_stable_and_reject():
    x = np.array([[0, 2, 2, 2, -1], [0.4, 1, 1.1, 0, 0]], "f")
    e = identity(5)
    valid = np.array([[1, 2], [2, 1]])
    assert certificate(x, e, valid)["boundary_equal"] == 1
    for wrong in ((1, 3), (0, 1), (3, 3), (4, 2)):
        test = valid.copy()
        test[0] = wrong
        with pytest.raises(ValueError):
            certificate(x, e, test)
    with pytest.raises(ValueError):
        certificate(x, e, valid, 0)


def test_other_weights_are_permutation_invariant():
    e = np.array([[0, 2, 3, 1], [1, 1, 3, 2], [2, 2, 2, 3], [3, 3, 3, 3]])
    x = np.array([[1.1, 1.1, 0.2, 0.0]], "f")
    assert certificate(x, e, np.array([[0]]))["omitted_ties"] == 1
