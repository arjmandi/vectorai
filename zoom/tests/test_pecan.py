import itertools

import numpy as np
import pytest

from src.pecan import Draws, bounds, simulate


def test_paying_one_tied_step_twice_cannot_recover_the_second_step():
    z = np.array([[7.0, 7.0]])
    d = Draws.make(np.zeros(1, int), np.array([[1], [2]]), np.array([1, 2]))
    assert d.visit(z).tolist() == d.slow(z).tolist() == [2]
    assert simulate(d, z, np.ones(1, int))[1] == [1]
    d = Draws.make(np.zeros(1, int), np.array([[2]]), np.array([2]))
    assert d.visit(np.array([[7.0, 6.0]])).tolist() == [1]


def test_two_request_exhaustive_ties_rises_inactive_and_broken_bursts():
    cluster = np.array([0, 1])
    w = np.array([[0, 0], [1, 0], [1, 1], [0, 2], [2, 1], [1, 3], [2, 3]])
    for bids in itertools.product((0.0, 1.0, 2.0), repeat=4):
        z = np.array(bids).reshape(2, 2)
        for k in range(5):
            d = Draws.make(cluster, w, (np.arange(len(w)) + k) % 7)
            assert np.array_equal(d.visit(z), d.slow(z))
            assert np.array_equal(simulate(d, z, np.zeros(2, int))[0], d.slow(z))


def test_random_variable_budget_exact_union_and_minimal_acquisitions():
    for seed in range(137):
        rng = np.random.default_rng(seed)
        n, width, g = rng.integers(1, [19, 9, 7])
        z = rng.integers(0, 7, (n, width)).astype(float)
        cluster = rng.integers(0, g, n)
        w = rng.integers(0, 4, (18, g))
        b = rng.integers(0, 3 * n * width, 18)
        d = Draws.make(cluster, w, b)
        goal = d.slow(z)
        assert np.array_equal(d.visit(z), goal)
        base = rng.integers(0, goal + 1)
        for method in ("loose", "exact"):
            seen, rounds = simulate(d, z, base, method)
            assert np.array_equal(seen, goal)
            assert sum(rounds) == (seen - base).sum()
            if method == "exact":
                assert len(rounds) == (goal - base).max()


def test_no_guessing_at_negative_weights_unpaid_history_or_fractional_budgets():
    cluster = np.arange(3)
    for w, b in ((np.full((1, 3), -1), [3]), (np.ones((1, 3)), [1.9]), (np.ones((1, 3)), [-1])):
        with pytest.raises(ValueError):
            Draws.make(cluster, w, np.array(b))
    q = np.array([[1.0, 0.0], [0.0, 0.0]])
    cap = np.array([[0.9, 0.0], [1.0, 0.5]])
    with pytest.raises(ValueError):
        bounds(q, np.array([0, 0]), cap)
    with pytest.raises(ValueError):
        bounds(q, np.array([1, 0]), cap[:, ::-1])
    assert np.array_equal(bounds(q, np.array([1, 0]), cap), np.array([[1.0, 0.9], [1.0, 0.5]]))


def test_heap_confirms_order_and_detects_a_missing_purchase():
    from src.pecan import verify

    z = np.array([[3.0, 6.0, 2.0], [3.0, 5.0, 4.0], [1.0, 0.0, 12.0]])
    d = Draws.make(
        np.array([1, 0, 1]), np.array([[2, 1], [1, 1], [0, 0], [0, 2]]), np.array([6, 3, 7, 30])
    )
    paid, calls = verify(d, z, d.visit(z))
    assert np.array_equal(paid, d.slow(z))
    assert calls.tolist() == [6, 3, 0, 8]
    with pytest.raises(ValueError):
        verify(d, z, np.array([1, 0, 0]))
