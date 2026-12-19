from itertools import product

import numpy as np
import pytest

from src.repair_cost import Gate, estimate, minimum, options, winner


@pytest.mark.parametrize("seed", range(200))
def test_lowest_cost(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 7)
    m = rng.integers(1, 5)
    score = rng.integers(-2, 3, (n, m))
    tie = rng.permutation(n)
    match = rng.random(score.shape) < 0.28
    price = rng.integers(0, 40, score.shape)

    def outcomes():
        for z in product(range(m), repeat=n):
            i = max(range(n), key=lambda j: (score[j, z[j]], -tie[j]))
            if match[i, z[i]]:
                yield sum(price[j, k] for j, k in enumerate(z))

    expected = min(outcomes(), default=None)
    got = minimum(score, match, price, tie)
    if expected is None:
        assert got is None
    else:
        p, z = got
        i = winner(score, tie, z)
        assert p == expected and match[i, z[i]]


@pytest.mark.parametrize("seed", range(10))
def test_gates(seed):
    g = np.random.default_rng(seed)
    x = g.normal(size=(64, 6))
    x[:, 5] = abs(x[:, 5])
    lens = g.integers(20, 120, len(x))
    padded = 8 * ((lens + 7) // 8)
    for rule in options():
        selected, cost = estimate(x, 6, lens, padded, rule)
        assert cost["teacher"] == selected.sum()
        assert cost["new_tokens"] == lens[selected].sum()
        assert cost["new_padded"] == padded[selected].sum()
        assert 0.5 <= cost["work"] <= 1.5
        assert 0.5 <= cost["raw"] <= 1.5
    strong = Gate("strength", 0.0, 0.1)
    assert np.array_equal(strong.repair(x), (x[:, 3] < 0.5 * x[:, 4]) | (x[:, 5] < 0.1))


def test_bad_keys():
    s = np.ones((2, 2))
    with pytest.raises(ValueError):
        minimum(s, s > 0, s.astype(int), np.zeros(2, dtype=int))
    with pytest.raises(ValueError):
        minimum(s, s > 0, -s.astype(int), np.arange(2))
    with pytest.raises(ValueError):
        Gate("fail").repair(np.zeros((2, 6)))
