from itertools import product

import numpy as np
import pytest

from src.bary_law import Problem, box, decode, direct, lift, norm2, project, system


def input_case(seed, dense=True):
    rng = np.random.default_rng(seed)
    n, m, d = rng.integers(2, 20, 3)
    exp = np.exp(rng.uniform(0.1, 4.0) * rng.normal(size=(n, m)))
    if not dense:
        exp[:, 0] = 0.0
        exp[0] = 0.0
        exp[0, -1] = 1.0
    p = exp / exp.sum(axis=1, keepdims=True)
    v = rng.normal(size=(m, d))
    v[:, 0] = 2.5
    k = rng.permutation(m)[: rng.integers(1, m + 1)] if dense else np.arange(m - 1)
    g = rng.normal(size=(n, m))
    return p, v, k, p * (g - (g * p).sum(axis=1, keepdims=True))


def enumerate_cone(x):
    """Enumerate all active sets without relying on a sorted order."""
    d = len(x) - 1
    best, cost = None, float("inf")
    for active in product((False, True), repeat=d):
        u = np.asarray(active)
        t = max(0.0, (d * x[0] + np.abs(x[1:][u]).sum()) / (d + u.sum()))
        cand = np.r_[t, np.clip(x[1:], -t, t)]
        test = norm2(cand - x)
        if test < cost:
            best, cost = cand, test
    return best


@pytest.mark.parametrize("d", range(1, 9))
def test_projection(d):
    trial = np.random.default_rng(d).normal(size=(12, d + 1))
    trial[0] = 0
    trial[1, 1:] = 1
    trial[2, 0] = -1e3
    x = project(trial)
    np.testing.assert_allclose(x, [enumerate_cone(t) for t in trial], atol=2e-15)
    np.testing.assert_allclose(project(x), x, atol=1e-14)
    assert np.all(x[:, :1] >= np.abs(x[:, 1:]))


@pytest.mark.parametrize("power", (0, 1, 2))
@pytest.mark.parametrize("dense", (False, True))
@pytest.mark.parametrize("seed", range(16))
def test_direct_step_and_ode(seed, dense, power):
    p, v, j, _ = input_case(seed, dense)
    center, radius = box(v)
    original = lift((v - center) / radius)
    problem = system(p, v, j, power)
    x = problem.euler(constrain=False)
    direct_step, alpha = direct(p, original, j, problem.w)
    assert (alpha >= 0).all()
    np.testing.assert_allclose(x, direct_step, atol=1e-10)
    np.testing.assert_allclose(x, problem.euler(), atol=1e-10)
    _, value = decode(x, v)
    assert np.max(value - v.max(0)) < 1e-12
    assert np.min(value - v.min(0)) > -1e-12
    gamma = problem.w[:, 0] * p[:, j].sum(1)

    def total(z):
        return gamma @ (problem.a @ z - problem.b)

    np.testing.assert_allclose(total(x), 0.0, atol=1e-12 * (1 + gamma.sum()))
    for t in (0.25, 1, 3):
        np.testing.assert_allclose(
            total(problem.exact(t)), np.exp(-t) * total(problem.x0), atol=1e-11 * (1 + gamma.sum())
        )
    e = problem.exact(1)
    errors = [np.linalg.norm(problem.euler(n, 1 / n, False) - e) for n in (1, 2, 4, 8, 16, 32)]
    assert np.all(np.diff(errors) <= 1e-10 * max(1.0, np.linalg.norm(e)))


@pytest.mark.parametrize("with_grad", (False, True))
@pytest.mark.parametrize("power", (0, 1, 2))
@pytest.mark.parametrize("seed", range(16))
def test_projection_descent(seed, power, with_grad):
    p, v, j, dp = input_case(seed, seed % 3 != 0)
    problem = system(p, v, j, power, dp if with_grad else None)
    x = problem.x0
    d = problem.diagonal
    frozen = d[:, 0] == 0
    s = np.sqrt(np.where(d > 0, d, 1))
    a = problem.a / s.T
    assert np.linalg.eigvalsh(a.T @ (problem.w * a)).max() <= 1.0 + 1e-12
    for _ in range(10):
        z = problem.x0 + project(x + problem.flow(x) - problem.x0)
        np.testing.assert_array_equal(z[frozen], problem.x0[frozen])
        incurred = problem.loss(z) + 0.5 * (d[:, 0] @ norm2(z - x))
        assert incurred <= problem.loss(x) + 1e-12 * (1 + problem.loss(x))
        x = z
    _, vals = decode(x, v)
    assert np.max(vals - v.max(0)) < 1e-12
    assert np.min(vals - v.min(0)) > -1e-12
    np.testing.assert_allclose(x, problem.euler(10))


def test_external_words_and_bound():
    p, v, j, dp = input_case(25)
    prob = system(p, v, j, dp=dp)
    x = prob.euler(4)
    reference = prob.b[: len(p), 1:]
    approx = p[:, j] @ x
    for s in (0.0, 0.02, 0.2, 2.0, 1e6):
        z = np.random.default_rng(42).normal(size=reference.shape) * 3
        true = (reference + s * z) / (1 + s)
        response = (approx[:, 1:] + s * z) / (approx[:, :1] + s)
        diff = (approx[:, 1:] - reference - (approx[:, :1] - 1) * true) / (approx[:, :1] + s)
        np.testing.assert_allclose(response - true, diff, atol=2e-15)
        limit = (
            (1 + np.mean(true**2, axis=1))
            * norm2(approx - lift(reference))
            / (p[:, j].sum(1) + s) ** 2
        )
        assert np.all(np.mean(diff**2, axis=1) <= limit + 1e-15)


def test_one_query_exact_on_observed_positions_and_zero_mass():
    p = np.array([[0, 0.1, 0.3, 0.6]])
    problem = system(p, np.eye(4), [0, 1, 2])
    np.testing.assert_allclose(problem.a @ problem.euler(), problem.b, atol=1e-15)
    assert np.array_equal(problem.x0[0], problem.euler()[0])
    zero = system(p, np.eye(4), [0])
    np.testing.assert_array_equal(zero.euler(), zero.x0)
    np.testing.assert_array_equal(zero.exact(4), zero.x0)


def test_more_learning_can_reverse_a_correct_answer():
    # The retained word means +1, the omitted word means -1. Only the probes prefer -1.
    v = np.array([[1.0], [-1.0]])
    train = system([[0.2, 0.8]], v, [0])
    test = system([[0.95, 0.05]], v, [0])
    prior = train.x0
    update = train.euler()
    assert train.loss(update) < 1e-30 < train.loss(prior)
    assert test.loss(update) > test.loss(prior)
    assert decode(prior, v)[1].item() > 0 > decode(update, v)[1].item()
    assert test.b[0, 1] > 0


@pytest.mark.parametrize("k", ([0, 0], [-1], [3], [], [0.0]))
def test_reject_invalid_subset(k):
    with pytest.raises(ValueError):
        system([[0.1, 0.2, 0.7]], np.eye(3), k)


def test_fail_closed():
    for value in (np.nan, np.inf, -0.01, 2.0):
        with pytest.raises(ValueError):
            system([[value, 1 - value]], np.eye(2), [0])
    with pytest.raises(ValueError):
        system([[0.3, 0.7]], np.eye(2), [0], dp=[[0.2, 0.1]])
    with pytest.raises(ValueError):
        Problem([[1]], [[1, 2]], [[0]], [[1, 1]])
    with pytest.raises(ValueError):
        project([[2]])
    with pytest.raises(ValueError):
        decode([[0, 1]], [[1]])
