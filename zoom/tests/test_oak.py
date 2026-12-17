from itertools import product

import numpy as np
import pytest

from src.oak import SCALE, agreement, allocations, direct, general, integral, kernel, quantize


def test_counterexample():
    gains = integral([[3, 0], [1, 6]])
    exact, nested, upper = kernel().gaps(gains)
    np.testing.assert_array_equal(exact, [0, 3, 7, 10, 10])
    np.testing.assert_array_equal(nested, [0, 1, 7, 10, 10])
    np.testing.assert_array_equal(upper, [0, 7, 14, 20, 20])
    np.testing.assert_array_equal(allocations(gains, [0, 2], [1]), [1, 0])
    np.testing.assert_array_equal(allocations(gains, [0, 2], [2]), [0, 2])
    np.testing.assert_array_equal(allocations(gains, [0, 2], [1], True), [0, 1])


def test_before_after():
    # The first budget here takes the best first step. At two, drop a prior singleton.
    a = integral([[8, 0], [0, 14]])
    np.testing.assert_array_equal(allocations(a, [0, 2], [2]), [0, 2])
    b = integral([[0, 15], [0, 11], [6, -1]])
    agreement(b)
    for k in range(7):
        np.testing.assert_array_equal(
            allocations(b, [0, 0, 3, 3], [0, k, 0]), allocations(b, [0, 3], [k])
        )


@pytest.mark.parametrize("b", range(1, 17))
@pytest.mark.parametrize("pattern", ("flat", "up", "down", "ties", "random", "ends"))
def test_small(b, pattern):
    rng = np.random.default_rng(7633 + b)
    y = rng.integers(-500, 501, (14, b))
    a = dict(
        flat=np.full_like(y, 10**9),
        up=np.sort(y, 1),
        down=np.sort(y, 1)[:, ::-1],
        ties=y % 3 - 1,
        random=y,
        ends=np.where(y > 11, 10**9, -(10**9)),
    )[pattern]
    assert agreement(a) == a.size + 1


@pytest.mark.parametrize("b", [1, 2, 3, 4, 5, 6, 7])
def test_literal(b):
    rng = np.random.default_rng(b)
    for n in (1, 2, 3, 4):
        x = rng.integers(-101, 101, (n, b))
        u = np.column_stack((np.zeros(n, int), np.cumsum(x, axis=1)))
        y = np.full(n * b + 1, -999999)
        for choice in product(range(b + 1), repeat=n):
            y[sum(choice)] = max(y[sum(choice)], sum(u[i, j] for i, j in enumerate(choice)))
        assert np.array_equal(direct(x), y)
        assert np.array_equal(general().values(integral(x)), y)


@pytest.mark.parametrize(
    "x", [[], [[]], [1], [[1.0]], [[np.inf]], [[True]], [[2**32]], [[-(10**9) - 1]], [[0] * 17]]
)
def test_integral(x):
    with pytest.raises(ValueError):
        integral(x)


@pytest.mark.parametrize(
    "x",
    [
        np.zeros((2, 0), "i"),
        np.zeros((2, 17), "i"),
        np.array([[-(10**9) - 1, 1]], "i"),
        np.array([[10**9 + 1, 1]], "i"),
        np.zeros((0, 2), "i"),
    ],
)
def test_invalid(x):
    for f in (kernel().reference, kernel().values, general().values):
        with pytest.raises(ValueError):
            f(x)


@pytest.mark.parametrize(
    "ptr,cost",
    [
        ([1, 2], [1]),
        ([0, 2, 1, 2], [0, 0, 1]),
        ([0, 2], [5]),
        ([0, 2], [-1]),
        ([0, 2], [1, 1]),
        ([0, 1], [1]),
        ([0, 0, 2], [1, 1]),
    ],
)
def test_cost(ptr, cost):
    for f in (kernel().batch, allocations):
        with pytest.raises(ValueError):
            f(np.zeros((2, 2), "i"), np.array(ptr, "i"), np.array(cost, "i"))


def test_bounds():
    x = np.arange(20).reshape(10, 2) / 137.0
    assert np.abs(quantize(x) / SCALE - x).max() <= 0.5 / SCALE
    for v in (np.nan, np.inf, 10.01, -100):
        with pytest.raises(ValueError):
            quantize(np.array([[v, 0]]))
