from itertools import product

import numpy as np
import pytest

from src.route import at, defects, greedy, independent, lexical, solve, validate, words


def all_paths(k):
    return np.asarray(
        [[sum(bits[j:]) for j in range(k)] for bits in product([0, 1], repeat=k - 1)], int
    )


@pytest.mark.parametrize("k", range(1, 11))
@pytest.mark.parametrize("seed", range(7))
def test_all_routes(k, seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(-16, 17, (2, 4, k, k))
    path = all_paths(k)
    validate(path)
    validate(greedy(x))
    z = at(x[..., None, :, :], path)
    assert np.array_equal(at(x, independent(x)), z.max(-2))
    steps = at(x, greedy(x))
    assert np.array_equal(steps[..., 0], z[..., 0].max(-1))
    value = solve(x)
    validate(value.starts)
    assert np.array_equal(value.value, z.sum(-1).max(-1))
    assert np.array_equal(value.value, at(x, value.starts).sum(-1))
    risk = solve(x, True)
    validate(risk.starts)
    best = z.max(-2, keepdims=True)
    assert np.array_equal(risk.value, (best - z).max(-1).min(-1))
    assert np.array_equal(risk.value, (best[..., 0, :] - at(x, risk.starts)).max(-1))
    # Independent offsets per width do not influence any of the policies.
    i, j = np.indices((k, k))
    shifted = x + rng.integers(-100, 101, k)[j - i]
    assert np.array_equal(solve(shifted).starts, value.starts)
    assert np.array_equal(solve(shifted, True).starts, risk.starts)
    assert np.array_equal(greedy(shifted), greedy(x))
    assert np.array_equal(independent(shifted), independent(x))


def test_ties_and_disjoint():
    x = np.ones((5, 5))
    assert not solve(x).starts.any()
    assert not solve(x, True).starts.any()
    assert not greedy(x).any()
    assert not independent(x).any()
    x[4, 4] = 2
    x[0, 1] = 3
    assert solve(x, True).value == 1
    assert solve(x).value == 7
    with pytest.raises(ValueError):
        validate(independent(x))
    count, total = defects(x)
    assert (count, total) == (2, 20)
    with pytest.raises(ValueError):
        at(x, np.ones(5, dtype=int))
    with pytest.raises(ValueError):
        solve(np.zeros((2, 4)))


@pytest.mark.parametrize("k", range(1, 14))
def test_estimated_control(k):
    rng = np.random.default_rng(k)
    counts = rng.integers(1, 10, k)
    begin = np.r_[0, counts.cumsum()]
    v, e = rng.normal(size=(2, 6, counts.sum()))
    hist = rng.integers(0, 4, (k, 4))
    weight = rng.random((5, 4))
    got = words(counts, v, e)
    for i, j in zip(*np.triu_indices(k), strict=True):
        a, b = begin[i], begin[j + 1]
        assert np.allclose(got[:, i, j], v[:, a:b].sum(1) + e[:, a : b - 1].sum(1))
    for rho in (0.0, 0.37, 1.0):
        x = lexical(hist, weight, rho)
        for i, j in zip(*np.triu_indices(k), strict=True):
            c = hist[i : j + 1].sum(0)
            assert np.allclose(x[:, i, j], weight @ [sum(rho**q for q in range(u)) for u in c])


@pytest.mark.parametrize("seed", range(30))
def test_regret_bound(seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((4, 9, 9))
    raw = rng.standard_normal(x.shape)
    error = raw - x
    a = solve(x)
    b = solve(raw)
    sigma = np.stack([np.ptp(error.diagonal(w, -2, -1), -1) for w in range(9)], -1)
    regret = a.value - at(x, b.starts).sum(-1)
    assert np.all(regret >= -1e-10)
    assert np.all(regret <= sigma.sum(-1) + 1e-10)
    robust = solve(raw, True)
    gap = (at(x, independent(x)) - at(x, robust.starts)).max(-1)
    assert np.all(gap - solve(x, True).value <= 2 * sigma.max(-1) + 1e-10)
