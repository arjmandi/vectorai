import numpy as np
import pytest
from scipy.special import softmax

from src.tangent import Memory, response
from src.tangent_remove import best, design, eliminate, nonnegative, pursuit, refit, surgeon, survey


def example(seed=412, n=53):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(27, 5))
    k = rng.normal(size=(n, 5))
    return q, Memory(k, np.zeros(n), rng.normal(size=(n, 4)))


@pytest.mark.parametrize("saturation", [False, True])
@pytest.mark.parametrize("block", [1, 6, 40])
def test_scores_by_deleting_every_entry(saturation, block):
    q, m = example()
    if saturation:
        q[3, 2] = 19
        m.k[4, 2] = 7
    fit = survey(q, m, block)
    out = response(q, m)
    for a, b in zip(fit.target.as_tuple(), out.as_tuple(), strict=True):
        np.testing.assert_allclose(a, b, rtol=3e-12, atol=5e-14)
    p = softmax(q @ m.k.T / np.sqrt(5), axis=1)
    np.testing.assert_allclose(fit.rms, np.sqrt(np.mean(p**2, axis=0)))
    np.testing.assert_allclose(design(fit, np.arange(len(m.k))), p, rtol=8e-8)
    np.testing.assert_allclose(np.max(fit.columns, axis=1), 1)
    costs = []
    for j in range(len(m.k)):
        ind = np.delete(np.arange(len(m.k)), j)
        after = response(q, Memory(m.k[ind], m.b[ind], m.v[ind]))
        costs.append(np.sum((after.y - out.y) ** 2))
    np.testing.assert_allclose(fit.removal, costs, atol=2e-10, rtol=3e-7)


@pytest.mark.parametrize("block", [1, 2, 3, 7, 100])
@pytest.mark.parametrize("ridge", [0.01, 1.0])
def test_reverse_ridge_by_independent_deletions(block, ridge):
    rng = np.random.default_rng(92)
    x = rng.normal(size=(34, 13))
    y = rng.normal(size=(34, 4))
    t = 6

    def solve(idx):
        m = x[:, idx]
        inv = np.linalg.inv(m.T @ m + ridge * np.eye(len(idx)))
        v = inv @ m.T @ y
        return np.sum((m @ v - y) ** 2) + ridge * np.sum(v**2), v, inv

    ind = np.arange(13)
    while len(ind) > t:
        individual = [solve(np.delete(ind, i))[0] for i in range(len(ind))]
        ind = np.delete(ind, np.argsort(individual)[: min(block, len(ind) - t)])
    keep, value, inv = eliminate(x, y, t, ridge, block)
    _, goal, ref = solve(ind)
    np.testing.assert_array_equal(keep, ind)
    np.testing.assert_allclose(value, goal, atol=1e-12)
    np.testing.assert_allclose(inv, ref, atol=1e-12)


@pytest.mark.parametrize("t", [1, 3, 8, 11, 16, 23, 48, 53])
def test_support_budget_refits_and_calibration(t):
    q, m = example()
    data = survey(q, m)
    i, large = surgeon(data, t)
    assert large == (t > 0.3 * len(m.k))
    j, w, rejected, restored = pursuit(data, t)
    assert 0 <= restored <= rejected <= len(m.k)
    assert w.min() >= np.exp(-7) and w.max() <= np.exp(7)
    for support, weights in [(i, None), (j, w), (best(data.rms, t), None)]:
        assert len(set(support)) == len(support) == t
        assert support.min() >= 0 and support.max() < len(m.k)
        for relative in (False, True):
            memory = refit(m, data, support, weights, relative)
            np.testing.assert_array_equal(memory.k, m.k[support])
            if relative:
                np.testing.assert_allclose(np.exp(memory.b).sum(), len(m.k))
            elif weights is None:
                assert np.max(abs(memory.b)) <= 3 + 1e-12
            a = data.columns[:, support] * np.exp(memory.b)
            a /= a.sum(1, keepdims=True)
            np.testing.assert_allclose(a.T @ (a @ memory.v - data.target.y), 0, atol=2e-8)


def test_refill_worst_case_and_invalid_input():
    q, m = example()
    q *= 0
    data = survey(q, m)
    ind, w, *_ = pursuit(data, 53)
    assert len(set(ind)) == len(w) == 53 and np.all(w > 0)
    with pytest.raises(ValueError):
        pursuit(data, 54)
    with pytest.raises(ValueError):
        eliminate(np.ones((4, 4)), np.ones((4, 4)), 5, 0)
    with pytest.raises(ValueError):
        best(data.rms, 0)


def test_box_step_on_identity():
    t = np.array([-2.0, 0.0004, 0.4, 4.0, 120.0])
    np.testing.assert_allclose(nonnegative(np.eye(len(t)), t), np.clip(t, np.exp(-3), np.exp(3)))
