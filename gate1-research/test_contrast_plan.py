from itertools import product

import numpy as np
import pytest
from contrast_plan import allocate, coverage, plan


def test_exact_budget_and_global_optimality():
    rng = np.random.default_rng(108)
    for k in (1, 2, 3):
        q = rng.random((5, 8))
        q /= q.sum(1, keepdims=True)
        for bits in range(0, 5 * k + 1):
            ids, take, value = plan(q, bits, k)
            assert take.sum() == bits
            assert np.array_equal(q.argmax(1), ids[:, 0])
            integer = np.rint(value * (1 << 20)).astype("i8")

            def score(v, integer=integer):
                return sum(integer[i, j] for i, j in enumerate(v))

            assert score(take) == max(
                score(v) for v in product(range(k + 1), repeat=5) if sum(v) == bits
            )


def test_two_bits_can_dominate_two_greedy_steps():
    q = np.array([[0.25, 0.25, 0.25, 0.25], [0.64, 0.36, 0.0, 0.0]])
    indices, x, val = plan(q, 2, 2)
    assert x.tolist() == [2, 0] and indices[0].tolist() == [0, 1, 2, 3]
    assert val[0, 2] + val[1, 0] > val[0, 1] + val[1, 1]
    with pytest.raises(ValueError):
        allocate(val, 5)
    with pytest.raises(ValueError):
        coverage(q * 2, 2)
    with pytest.raises(ValueError):
        coverage(q, 3)


def test_single_bit_matches_highest_runner_up():
    q = np.array([[0.8, 0.2], [0.6, 0.4], [0.59, 0.41], [0.7, 0.3]])
    _, x, _ = plan(q, 2, 1)
    assert x.tolist() == [0, 1, 1, 0]
