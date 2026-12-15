import numpy as np
import pytest

from src.inspection_pairs import Policy, full, inspect


@pytest.mark.parametrize("seed", range(30))
def test_exact_despite_ties_and_order(seed):
    rng = np.random.default_rng(seed)
    n, k = 71, 1 + seed % 9
    base = rng.integers(-6, 7, (n, k))
    lengths = rng.integers(1, k + 1, n)
    values = rng.integers(-8, 7, (n, k, 2))
    cfg = Policy(seed % 7, seed % 3, seed % 4, (seed % 9) - 7, seed % 2 + 1)
    called = np.zeros_like(values)

    def observe(i, j, r):
        assert np.all(j < lengths[i]) and np.all(r < cfg.directions)
        assert not called[i, j, r].any()
        called[i, j, r] += 1
        return values[i, j, r]

    z = inspect(base, lengths, observe, cfg)
    expected = full(base, lengths, values, cfg)
    np.testing.assert_array_equal(z.choice, expected)
    assert np.array_equal(called, z.opened)
    assert np.all(z.margin >= 0)
    # Freely change all unobserved values, including the opposite order.
    other = np.where(called, values, rng.uniform(-1.0e4, 1.0e4, values.shape))
    np.testing.assert_array_equal(full(base, lengths, other, cfg), expected)


def test_span_precisely_on_decision_boundary():
    cfg = Policy(4, 1, 1, 0, 2)
    base = np.array([[4, 0], [1, 1], [-1, -1], [3, 4]])
    v = np.array([[[0, 0], [0, 0]], [[1, 0], [0, 0]], [[0, 0], [0, 0]], [[5, 5], [-5, 0]]])
    z = inspect(base, np.full(4, 2), lambda i, j, r: v[i, j, r], cfg)
    assert z.choice.tolist() == [0, 0, 2, 0]
    assert z.opened.sum((1, 2)).tolist() == [0, 1, 0, 3]
    assert z.margin.tolist() == [0, 0, 1, 0]


def test_reject_invalid_measurement():
    cfg = Policy(2, 1, 1, -1, 2)
    with pytest.raises(ValueError):
        inspect([[1, 0]], [2], lambda i, j, r: np.full(len(i), np.nan), cfg)
    with pytest.raises(ValueError):
        Policy(-1, 1, 2, 0.1)
