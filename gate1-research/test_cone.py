"""Exact integer geometry, with receiver-only grouping and equality on closed sides."""

import numpy as np
import pytest
from cone_metric import INF, distance, radii, support


def test_corner():
    z = np.array([[[3, -2, 7], [0, 2, 2], [5, 4, 0]]])
    s = np.array([[-1, 1, 0]], "i1")
    c = np.array([[1, 1, -1]])
    assert distance(z, s, c).tolist() == [[13, 0, 16]]
    # The first distance is attained at the corner (1,1,7).
    for x in range(-4, 2):
        for y in range(1, 7):
            assert (3 - x) ** 2 + (-2 - y) ** 2 >= 13


def test_radii():
    d = np.array([[0, 256, 1], [257, 0, 4], [10000000, 3, 10], [0, 9, 10]])
    required = np.eye(3, dtype=bool)[[1, 0, 0, 0]]
    groups = np.array([0, 2, 3, 4])
    code = radii(d, required, groups)
    assert code.tolist() == [1, 0, 2, INF, 0]
    valid = np.ones_like(required)
    keep = support(d, valid, groups, code)
    assert np.all((required & keep).any(1))
    assert keep[-1].tolist() == [True, False, False]
    with pytest.raises(ValueError):
        support(d, np.zeros_like(required), groups, code)
    with pytest.raises(ValueError):
        radii(d, np.zeros_like(required), groups)


def test_closed_face():
    z = np.array([[[2], [3]]])
    v = distance(z, np.array([[-1]]), np.array([[2]]))
    assert v.tolist() == [[0, 1]]


def test_overflow_rejected():
    with pytest.raises(ValueError):
        distance(np.array([[[1 << 51]]]), np.array([[1]]), np.array([[0]]))
