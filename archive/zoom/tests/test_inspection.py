import shutil

import numpy as np
import pytest

from src.inspection import Sensor, choose, independent, profit, reservation


def sensor(rng, n):
    return Sensor(rng.dirichlet(np.ones(n)), rng.dirichlet(np.ones(n)), rng.uniform(size=n))


def test_pruning_does_not_change_finite_tree():
    rng = np.random.default_rng(59)
    for _ in range(35):
        s = sensor(rng, 4)
        inputs = (rng.dirichlet(np.ones(5))[:4], s, rng.uniform(0.0, 0.4), rng.uniform() * 0.8, 1.0)
        assert np.isclose(profit(*inputs), profit(*inputs, prune=False), atol=1.0e-12)


def test_an_option_with_negative_immediate_value_can_open_a_valuable_search():
    # Guaranteed chance for a later candidate makes a forced first choice worthwhile.
    s = Sensor(np.array([0.5, 0.5]), np.array([0.5, 0.5]), np.ones(2))
    assert profit([0.1], s, 0.05, 0.14, 1) == 0
    assert profit([0.1, 0.6], s, 0.05, 0.14, 1) > 0.3


def test_future_signals_cannot_change_a_stop():
    s = Sensor(np.array([0.99, 0.01]), np.array([0.01, 0.99]), np.array([0.1, 0.9]))
    assert choose([0.9, 0.05, 0.01], [1, None, None], s, 0.025) == (0, 1)


def test_correct_reservation_equation_with_cost_above_max():
    rng = np.random.default_rng(32)
    weights = rng.dirichlet(np.ones(5), size=(23, 6))
    v = rng.uniform(size=weights.shape)
    for cost in [0.0, 0.04, 0.42, 1.3]:
        z = reservation(v, weights, cost)
        assert np.allclose((weights * np.maximum(0.0, v - z[:, :, None])).sum(2), cost)
    p = rng.dirichlet(np.ones(7), size=23)[:, :6]
    w, n, opened = independent(p, rng.integers(0, 5, size=p.shape), sensor(rng, 5), 0.05)
    assert np.all(opened[np.arange(len(w)), w]) and np.all(opened.sum(1) == n)


@pytest.mark.skipif(shutil.which("c++") is None, reason="Optional native toolchain")
def test_native_matches_reference():
    from experiments.inspect_native import choose as native

    rng = np.random.default_rng(93)
    for _ in range(5):
        s = sensor(rng, 3)
        p = rng.dirichlet(np.ones(6), size=100)[:, :5]
        sig = rng.integers(0, 3, size=p.shape)
        price = rng.uniform(0.001, 0.13)
        for one in [False, True]:
            out = native(p, sig, s, price, one)
            ref = [choose(x, y, s, price, one) for x, y in zip(p, sig, strict=True)]
            np.testing.assert_array_equal(out[:2].T, ref)


def test_invalid_probabilities():
    with pytest.raises(ValueError):
        Sensor(np.array([0.1, 0.8]), np.array([0.1, 0.9]), np.array([1.0, 0.0]))
