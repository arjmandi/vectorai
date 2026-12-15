import itertools

import numpy as np
import pytest

from src.claim_sheet import Topics
from src.native import extension
from src.sole_independent import Additive


@pytest.mark.parametrize("seed", range(115))
def test_force(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 10
    coins = rng.integers(1, 11, size=n)
    reward = rng.normal(size=n)
    z = rng.choice([-1, 0, 1], n, p=[0.1, 0.75, 0.15])
    cap = rng.integers(coins @ (z == 1), coins.sum() + 10)
    if seed % 5 == 0:
        reward[:] = 0
    matrix = np.array(list(itertools.product([False, True], repeat=n)))
    trial = matrix[(matrix @ coins <= cap) & np.all((z == 0) | (matrix == (z > 0)), axis=1)]
    got, mask = extension("sole_limits").both(reward, coins, z, cap)
    total = trial @ reward
    assert (trial == mask).all(1).any()
    assert mask @ reward == pytest.approx(total.max())
    for i, t in itertools.product(range(n), [0, 1]):
        win = total[trial[:, i] == t].max(initial=-np.inf)
        assert got[t, i] == pytest.approx(win, abs=1e-10)


@pytest.mark.parametrize("seed", range(93))
def test_certificate(seed):
    rng = np.random.default_rng(seed + 11)
    n, d = (1 + seed % 10, 2 + seed % 6)
    costs = rng.integers(1, 7, size=n)
    cap = rng.integers(0, costs.sum() + 5)
    prob = rng.uniform(0, 0.95, size=(n, d))
    if seed % 3 == 0:
        prob[:, 0] = 0
    w = rng.uniform(size=d)
    fast = Additive(prob, costs)
    full = Topics(prob, prob, costs)
    possible = np.array(list(itertools.product([False, True], repeat=n)))
    possible = possible[possible @ costs <= cap]
    np.testing.assert_allclose(fast.gains(possible), full.gains(possible), atol=1e-11)
    np.testing.assert_allclose(fast.value(possible, w), full.value(possible, w), atol=1e-11)
    exact = float(full.value(possible, w).max())
    for s in (1, 3, 513):
        new = fast.optimize(w, cap, nodes=s, screens=1, per_topic=True)
        assert new.upper >= exact - 1e-10
        assert new.value == pytest.approx(full.value(new.mask, w))
        if s == 513:
            assert new.value == pytest.approx(exact, abs=1e-9)
    for price in [0.0, 0.2]:
        score, mask = fast.linear(w, cap, price=price)
        truth = full.gains(possible) @ w - price * (possible @ costs)
        assert score[0] == pytest.approx(truth.max())
        assert (possible == mask[0]).all(1).any()


def test_input_limits():
    f = extension("sole_limits").both
    for v, c, z, b in [
        ([1], [1], [1], 0),
        ([1], [-1], [0], 0),
        ([1], [1], [-3], 0),
        ([np.nan], [1], [0], 1),
        ([0], [100000000], [0], 100000000),
    ]:
        with pytest.raises(ValueError):
            f(v, c, z, b)
