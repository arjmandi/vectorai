from itertools import combinations

import numpy as np
import pytest
from scipy.optimize import approx_fprime
from scipy.special import softmax

from src.coalition import Distribution, descriptors, fit, loss, observed, weights


def random_case(seed, n=1, p=8, n_topics=3):
    rng = np.random.default_rng(seed)
    x, m, f = descriptors(
        rng.normal(size=(n, p)),
        rng.random((n, n_topics, p)) < 0.5,
        rng.normal(size=(n, n_topics)),
        rng.integers(1, p * 2, size=(n, n_topics)),
    )
    totals = rng.integers(1, 5, size=n)
    hits = np.zeros((n, p), bool)
    for i, t in enumerate(totals):
        hits[i, rng.choice(p, rng.integers(t + 1), replace=False)] = True
    theta = rng.normal(size=f.shape[3] + 2)
    theta[:2] = [rng.uniform(0.4, 2.0), rng.uniform(0.0, 6.0)]
    table = np.tril(rng.random((n, 5, 5)))
    table[:, 0] = 0
    table /= table.sum((1, 2), keepdims=True)
    return x, m, f, hits, totals, theta, table


@pytest.mark.parametrize("seed", range(101))
def test_law_against_every_explanation(seed):
    x, m, f, hits, t, theta, table = random_case(seed, p=8)
    w, topic = weights(theta, x, m, f)
    case = Distribution.from_components(w, table, topic)
    target = hits[0]
    h = int(target.sum())
    observed_probability = 0.0
    share = np.zeros(8)
    hit = share.copy()
    complete = 0.0
    order = np.random.default_rng(seed + 3).permutation(8)
    for k in range(5):
        seq = np.array(list(combinations(range(8), k)), int)
        product = w[0][:, seq].prod(2)
        product /= product.sum(1, keepdims=True)
        for size in range(max(k, 1), 5):
            prob = topic[0, size] @ product
            if (size, k) == (t[0], h):
                keep = (seq == np.flatnonzero(target)).all(1)
                observed_probability = prob[keep].sum()
            mass = table[0, size, k] * prob
            if size == k:
                complete += mass[np.isin(seq, order[:5]).all(1)].sum()
            for col in seq.T:
                np.add.at(hit, col, mass)
                np.add.at(share, col, mass / size)
    np.testing.assert_allclose(case.share[0], share, rtol=1e-11)
    np.testing.assert_allclose(case.hit[0], hit, rtol=1e-11)
    y, c, u = case.gain(0, order, (1, 3, 5))
    v = share[order].cumsum()[[0, 2, 4]].mean()
    np.testing.assert_allclose([y, c, u], [complete + v / 2, complete, v], rtol=1e-11)
    logp = observed(theta, x, m, hits, f[np.arange(1), t])[0]
    assert np.exp(logp.item()) == pytest.approx(observed_probability, rel=1e-10)


@pytest.mark.parametrize("seed", range(17))
def test_derivative(seed):
    x, m, f, h, t, a, _ = random_case(seed, 21, 17, 5)
    features = f[np.arange(len(t)), t]

    def objective(v):
        return loss(v, x, m, h, features, 0.7)

    real = objective(a)[1]
    expected = approx_fprime(a, lambda v: objective(v)[0], 1e-6)
    np.testing.assert_allclose(real, expected, rtol=2e-5, atol=5e-5)


def test_pooled_null():
    x, m, f, h, t, _, table = random_case(320, 121, 15, 3)
    for null in (False, True):
        a, b = fit(x, m, f, h, t, null=null)
        assert np.isfinite(b["nll"])
        w, prior = weights(a, x, m, f, null=null)
        law = Distribution.from_components(w, table, prior)
        if null:
            assert b["posterior"] == 1
            np.testing.assert_array_equal(np.argsort(-law.share), np.argsort(-x))


@pytest.mark.parametrize("seed", range(21))
def test_stiff(seed):
    rng = np.random.default_rng(seed)
    w = 10.0 ** rng.uniform(-33, -4, size=(3, 10, 512))
    w[:, :, 0] = 1
    w[:, :, 1] = 1e-1
    topic = softmax(rng.normal(size=(3, 5, 10)), axis=2)
    t = np.zeros((3, 5, 5))
    t[:, 4, 4] = 1
    d = Distribution.from_components(w, t, topic)
    np.testing.assert_allclose(d.hit[:, :2], 1, atol=0.05)
    np.testing.assert_allclose(d.share.sum(1), 1)
    np.testing.assert_allclose(d.gain(2, np.arange(512), (512,)), [1.5, 1, 1])


def test_reject():
    x, m, f, h, t, a, table = random_case(9, 8)
    w, prior = weights(a, x, m, f)
    with pytest.raises(ValueError):
        Distribution.from_components(w, table * 0.1, prior)
    with pytest.raises(ValueError):
        Distribution.from_components(w, table, prior * 0.5)
    with pytest.raises(ValueError):
        fit(x, m, f, h, np.zeros_like(t))
    case = Distribution.from_components(w, table, prior)
    for order in [[0] * 8, [0, 1, 2, 3], list(range(1, 9))]:
        with pytest.raises(ValueError):
            case.gain(0, order)
