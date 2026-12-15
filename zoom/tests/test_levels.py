from itertools import product

import numpy as np
import pytest

from src.levels import audit, choose, fragments, solve, utility


def check(c, a, p, b):
    f = solve(c, a, p, b)
    u = f.level
    n = len(c)
    z = audit(u, c, a, p, b)
    assert abs(z.balance) < 1e-10
    assert z.residual < 1e-9 and z.gap < 1e-16
    assert 1 <= f.calls <= 2 * n - 1
    assert f.depth <= n
    levels = np.unique(u)
    price = np.r_[levels[0] - 1, levels, (levels[1:] + levels[:-1]) * 0.5, levels[-1] + 1]
    masks = np.array(list(product([False, True], repeat=n)))
    costs = masks @ c
    rewards = np.array([utility(m, a, p, b) for m in masks])
    last = np.ones(n, bool)
    for t in sorted(price):
        extreme = rewards - costs * t
        selection = masks[extreme > extreme.max() - 1.0e-10]
        with_ties = f.reveal(t)
        without = f.reveal(t, False)
        assert np.all(with_ties <= last)
        assert np.array_equal(selection.any(0), with_ties)
        assert np.array_equal(selection.all(0), without)
        direct = choose(c, a, p, t, b)
        assert abs(utility(direct, a, p, b) - t * (c @ direct) - extreme.max()) < 1.0e-9
        last = with_ties


@pytest.mark.parametrize("seed", range(56))
def test_exhaustive(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 8
    c = rng.integers(1, 11, n)
    i = rng.integers(0, n, rng.integers(1, n * 6))
    j = rng.integers(i + 1, n + 1)
    a = np.stack([i, j], axis=-1)
    p = rng.integers(0, 6, len(a))
    b = rng.integers(-2, 3, n)
    check(c, a, p, b)


def test_weighted_and_empty():
    check(np.array([1.0, 2.0, 3.0, 1.0]), [], [], np.array([4.3, 1.0, 2.0, -3.0]))
    check(
        np.ones(6),
        [[0, 6], [1, 3], [2, 4], [2, 3], [4, 6]],
        [0.05, 0.2, 0.3, 0.2, 0.25],
        np.zeros(6),
    )


def test_requirements_cannot_be_split():
    c = np.ones(3)
    f = solve(c, [[0, 2], [2, 3]], [1.0, 0.49])
    assert np.allclose(f.level, [0.50, 0.50, 0.49])
    # At a hard cap of one it is better to take the last token. Any prefix
    # sorted by price starts with a member of the pair and receives zero.
    assert not f.reveal(0.51).any()
    assert f.reveal(0.5).sum() == 2
    assert utility([1, 0, 0], [[0, 2], [2, 3]], [1.0, 0.49]) == 0
    assert utility([0, 0, 1], [[0, 2], [2, 3]], [1.0, 0.49]) == 0.49


def test_change_time_and_budget_are_distinct():
    f = solve([1, 1, 1], [[0, 2], [2, 3]], [0.8, 0.2])
    np.testing.assert_allclose(f.trajectory(0), 0)
    np.testing.assert_allclose(f.trajectory(np.log(2)), [0.2, 0.2, 0.1])
    assert np.array_equal(f.trajectory(3) > 0.24, f.level > 0.24 / (-np.expm1(-3)))
    with pytest.raises(ValueError):
        f.trajectory(-1)


def test_broken_primal_prices_have_an_honest_gap():
    c = np.ones(4)
    a = [[0, 2], [2, 4], [0, 3]]
    p = [1.0, 0.6, 0.4]
    b = np.zeros(4)
    u = np.array([0.0, 0.3, 0.4, 0.7])
    witness = audit(u, c, a, p, b)
    assert witness.residual > 0.01
    for t in np.linspace(-1, 1, 100):
        exact = choose(c, a, p, t)
        guess = u > t
        diff = (utility(exact, a, p) - t * sum(exact)) - (utility(guess, a, p) - t * sum(guess))
        assert -1e-10 <= diff <= witness.residual + 1e-10


def test_prefer_connected_runs():
    h, w, b = fragments(6, 0.03, boundaries=[3])
    for m in product([False, True], repeat=6):
        count = sum(1 for i, v in enumerate(m) if v and (i in [0, 3] or not m[i - 1]))
        assert utility(m, h, w, b) == pytest.approx(-0.03 * count)
    z = solve([1] * 6, h, w, b)
    assert np.allclose(z.level, -0.01)


@pytest.mark.parametrize(
    "c,a,p,b",
    [
        ([], [], [], None),
        ([1, 0], [], [], None),
        ([np.nan], [], [], None),
        ([1], [[0, 2]], [1], None),
        ([1], [[0, 0]], [1], None),
        ([1], [[-1, 1]], [1], None),
        ([1], [[0, 1]], [-1], None),
        ([1], [[0, 1]], [1], [2, 2]),
        ([1], [[0.4, 0.8]], [1], None),
        ([1], [[0, 1]], [], None),
    ],
)
def test_bad_input(c, a, p, b):
    with pytest.raises(ValueError):
        solve(c, a, p, b)
