"""Independent identities for attention and changes with strength."""

import numpy as np
import pytest
from scipy.special import logsumexp, softmax

from src.tangent import (
    Memory,
    Regression,
    average,
    cells,
    constraints,
    features,
    match,
    response,
    zero,
)
from src.tangent_data import Questions, load, pool, save


def toy(seed=22, n=37, d=3, v=2):
    rng = np.random.default_rng(seed)
    return (
        rng.normal(size=(11, d)),
        Memory(rng.normal(size=(n, d)), rng.normal(size=n), rng.normal(size=(n, v))),
    )


@pytest.mark.parametrize("scale", [0.0, 0.1, 1, 30])
@pytest.mark.parametrize("block", [1, 5, 23])
def test_scores_and_log_strength_derivatives(scale, block):
    q, m = toy()
    q *= scale
    x = q @ m.k.T / np.sqrt(q.shape[1])
    target = response(q, m, block)

    def evaluate(t):
        log = t * x + m.b
        return softmax(log, axis=1) @ m.v, logsumexp(log, axis=1)

    y, z = evaluate(1)
    np.testing.assert_allclose(target.y, y, atol=2e-14)
    np.testing.assert_allclose(target.z, z, atol=2e-14)
    eps = 1e-6
    pos = evaluate(np.exp(eps))
    neg = evaluate(np.exp(-eps))
    for j, diff in enumerate([target.d, target.slope]):
        np.testing.assert_allclose(diff, (pos[j] - neg[j]) / (2 * eps), rtol=3e-7, atol=3e-8)
    np.testing.assert_allclose(target.loss(target), 0)
    p, d, _, _ = features(q, m)
    np.testing.assert_allclose(p.sum(1), 1)
    np.testing.assert_allclose(d.sum(1), 0, atol=3e-14)


def test_laplacian_and_query_dimension():
    q, m = toy()
    z, k, v, c, a = zero(m)
    d = q.shape[1]
    eps = 1e-5
    source = response(np.zeros((1, d)), m)
    np.testing.assert_allclose(source.z, z)
    np.testing.assert_allclose(source.y[0], v)

    def evaluate(step):
        dot = step * np.eye(d) @ m.k.T / np.sqrt(d) + m.b
        p = softmax(dot, axis=1)
        return logsumexp(dot, axis=1), p @ m.v, p @ m.k / np.sqrt(d)

    f, g = evaluate(eps), evaluate(-eps)
    for i, ref in enumerate((k / np.sqrt(d), a / np.sqrt(d), c / d)):
        np.testing.assert_allclose((f[i] - g[i]) / (2 * eps), ref, atol=1e-9)


@pytest.mark.parametrize("seed", [1, 2, 4, 17])
def test_partitions_and_whitening(seed):
    q, m = toy(seed)
    m = Memory(m.k, np.zeros_like(m.b), m.v)
    part = cells(m.k, 8)
    np.testing.assert_array_equal(np.sort(np.concatenate(part)), np.arange(len(m.k)))
    assert max(map(len, part)) - min(map(len, part)) <= 1
    compact = average(m, 8)
    for i in [0, 1, 2]:
        np.testing.assert_allclose(zero(compact)[i], zero(m)[i], atol=1e-13)
    before = match(m, compact)
    solution = Regression(q, before, response(q, m)).fit(1e-3, 0.5, constraints(m, before))
    for u, v in zip(zero(solution), zero(m), strict=True):
        np.testing.assert_allclose(u, v, atol=1e-11)
    assert solution.cast().size == 8 * (1 + 3 + 2) * 4


@pytest.mark.parametrize("tangent", [0, 0.125, 0.5])
@pytest.mark.parametrize("penalty", [1e-4, 1.0])
def test_ridge_by_independent_augmented_design(tangent, penalty):
    q, m = toy()
    _, small = toy(40, n=8)
    truth = response(q, m)
    p, g, *_ = features(q, small)
    a = np.vstack((p, np.sqrt(tangent) * g))
    target = np.vstack((truth.y, np.sqrt(tangent) * truth.d))
    t = np.sqrt(penalty * np.sum(a * a) / 8)
    x = np.vstack((a, t * np.eye(8)))
    rhs = np.vstack((target, t * small.v))
    expected = np.linalg.lstsq(x, rhs, rcond=None)[0]
    reg = Regression(q, small, truth)
    answer = reg.fit(penalty, tangent)
    np.testing.assert_allclose(answer.v, expected, rtol=2e-10, atol=5e-12)
    c, h = constraints(m, small)
    kkt = np.block([[x.T @ x, c.T], [c, np.zeros((len(c), len(c)))]])
    expected = np.linalg.solve(kkt, np.vstack((x.T @ rhs, h)))[:8]
    np.testing.assert_allclose(
        reg.fit(penalty, tangent, (c, h)).v, expected, rtol=1e-10, atol=1e-11
    )


def test_ordered_signals_and_boundaries(tmp_path):
    q, m = toy()
    saved = tmp_path / "choice.npz"
    save(saved, {"full_0": m, "subset": m})
    data = load(saved)
    assert set(data) == {"full_0", "subset"}
    for val in data.values():
        np.testing.assert_array_equal(val.k, m.k.astype("f"))
        np.testing.assert_array_equal(val.v, m.v.astype("f"))
        np.testing.assert_array_equal(val.b, m.b.astype("f"))
    ptr = np.array([0, 2, 7, len(q)])
    collection = Questions(q, q, ptr, np.array(["a", "b", "a"]))
    np.testing.assert_allclose(
        collection.pool(q),
        np.stack([q[x:y].mean(0) for x, y in zip(ptr[:-1], ptr[1:], strict=True)]),
    )
    with pytest.raises(ValueError):
        pool(q, np.array([0, 1, 1, len(q)]))


def test_bad_problems():
    q, m = toy()
    with pytest.raises(ValueError):
        Memory(m.k, m.b[:-1], m.v)
    with pytest.raises(ValueError):
        Memory(m.k, m.b, m.v * np.nan)
    with pytest.raises(ValueError):
        response(q[:0], m)
    with pytest.raises(ValueError):
        response(q, m, 0)
    with pytest.raises(ValueError):
        response(q[:, 1:], m)
    with pytest.raises(ValueError):
        cells(m.k, 3)
    with pytest.raises(ValueError):
        average(m, 8)
    with pytest.raises(ValueError):
        Regression(q, m, response(q, m)).fit(0, 0)
    with pytest.raises(ValueError):
        match(m, Memory(m.k * 0, m.b, m.v))
