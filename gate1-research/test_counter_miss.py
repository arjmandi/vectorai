"""The isolated threshold is analytical and is only about a single pair of alternatives."""

import math

import pytest
from counter_miss import threshold


@pytest.mark.parametrize("log_factor", [-0.2, 0.0, 0.45])
def test_root(log_factor):
    a, b, x, y = 2, 1, 1, 5
    k = threshold(a, b, x, y, log_factor)
    assert 0 < k < 1
    assert abs(log_factor + math.log(a + k * x) - math.log(b + k * y)) < 1e-14


@pytest.mark.parametrize("log_factor", [0, 10, -10, -1100, 1100])
def test_no_root(log_factor):
    assert threshold(1, 1, 4, 4, log_factor) is None
