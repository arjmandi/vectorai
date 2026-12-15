from itertools import combinations, product

import numpy as np
import pytest
from scipy.special import softmax

from src.library_dp import SCALE, allocate, envelope, rewards
from src.library_route import Gate, Titles, posterior, prefix_free, quantity


@pytest.mark.parametrize("seed", range(25))
def test_law(seed):
    rng = np.random.default_rng(seed)
    n, m, d = 4, 6, 4
    x = -np.sort(rng.normal(size=(n, m)) * [0.1, 1, 4, 0, 9, 30], axis=1)
    c = rng.dirichlet(np.ones(d), size=n)
    alpha = rng.uniform(0.25, 2)
    a, b = rewards(x, c, alpha)
    for i in range(n):
        z = np.maximum(-40.0, (x[i] - x[i, 0]) * alpha)
        exact = np.zeros((2, m + 1))
        for r in range(1, d + 1):
            ids = np.array(list(combinations(range(m), r)))
            p = softmax(z[ids].sum(1)) * c[i, r - 1]
            found = (ids[:, :, None] < np.arange(m + 1)).mean(1)
            exact[0] += p @ (found == 1.0)
            exact[1] += p @ found
        np.testing.assert_allclose(a[i], exact[0], rtol=1.0e-12)
        np.testing.assert_allclose(b[i], exact[1], rtol=1.0e-12)
    np.testing.assert_allclose(a[:, :3], rewards(x, c, alpha, 2)[0])
    assert np.all(a[:, : d + 1] <= envelope(c, 1) + 1.0e-10)
    assert np.all(b[:, : d + 1] <= envelope(c, 0) + 1.0e-10)


def exhaustive(x, cap):
    k = x.shape[0]
    options = []
    for take in product(range(cap + 1), repeat=k):
        if sum(take) == cap:
            options.append((int(x[np.arange(k), take].sum()), tuple(-a for a in take[::-1])))
    best, t = max(options)
    return best, -np.array(t[::-1])


@pytest.mark.parametrize("seed", range(75))
def test_route_certificate(seed):
    rng = np.random.default_rng(seed)
    b, d, n = 4, 4, 2
    k = rng.integers(1, 7)
    levels = sorted(set([1, int(k), int((k + 1) // 2)]))
    prob = -np.sort(-rng.dirichlet(np.ones(b) * 0.6, size=n), axis=1)
    count = rng.dirichlet(np.ones(d), size=n)
    if seed % 5 == 1:
        prob[:] = 0.25
    if seed % 3 == 2:
        count[:] = np.eye(4)[seed % 4]
    x = -np.sort(rng.normal(size=(n * b, 8)) * rng.choice([0, 2, 5]), axis=1)
    c, f = [v.reshape(n, b, -1) for v in rewards(x, np.repeat(count, b, axis=0), 1.0, int(k))]
    blend = (seed % 3) / 2
    s = 1 + seed % 3
    target = allocate(prob, count, c, f, blend, levels)
    before = None
    for rule in ("sum", "step", "count"):
        p = allocate(prob, count, c[:, :s], f[:, :s], blend, levels, rule)
        assert np.all(target.gain <= p.ceiling)
        assert np.all(p.gain <= target.gain)
        if before is not None:
            assert np.all(before >= p.ceiling)
        before = p.ceiling
    high = envelope(count, blend)[:, np.minimum(np.arange(k + 1), d)]
    val = np.minimum(high[:, None], blend * c + (1 - blend) * f)
    expected = val.copy()
    expected[:, s:] = high[:, None]
    for i in range(n):
        for j, cap in enumerate(levels):
            a, row = exhaustive(np.floor(prob[i, :, None] * SCALE * val[i]), cap)
            u, _ = exhaustive(np.floor(prob[i, :, None] * SCALE * expected[i]), cap)
            assert target.gain[i, j] == a
            np.testing.assert_array_equal(target.counts[i, j], row)
            assert p.ceiling[i, j] == u
            if p.stop()[i]:
                np.testing.assert_array_equal(p.counts[i, j], row[:s])
                assert not row[s:].any()


@pytest.mark.parametrize("seed", range(15))
def test_order_independent_title_summary(seed, tmp_path):
    docs = [["A white rabbit.", "Tea with Alice?"], ["the river", "The river and Joe"], ["A B C"]]
    questions = ["How did Alice meet the rabbit?", "", "Where was the river?", "A A B"]
    titles = Titles.from_text(docs)
    titles.save(tmp_path / "data.npz")
    new = Titles.load(tmp_path / "data.npz")
    f = new.fields(questions)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(docs))
    g = Titles.from_text([docs[j] for j in order]).fields(questions[::-1])
    np.testing.assert_allclose(f[::-1, order, :], g, atol=2.0e-14)
    np.testing.assert_allclose(titles.fields(questions), f)
    w = quantity(questions).shape[1]
    gate = Gate(rng.normal(size=f.shape[2]), rng.normal(size=(w, 4)), np.zeros(w), np.ones(w))
    gate.save(tmp_path / "gate.npz")
    p, q = Gate.load(tmp_path / "gate.npz").predict(titles, questions)
    for j, s in enumerate(questions):
        a, b = gate.predict(new, [s])
        np.testing.assert_allclose(p[j], a[0])
        np.testing.assert_allclose(q[j], b[0])
    assert prefix_free(questions[0]) == "How did someone meet the rabbit?"


@pytest.mark.parametrize("steps", [1, 2, 4, 32, 64, 256])
def test_field(steps):
    score = np.array([[0.25, 1, -1, 0.25], [7, 2, 5, 0], [1, 1, 1, 1]])
    x = score - score.max(1, keepdims=True)
    u = np.ones_like(x)
    for _ in range(steps):
        u = np.maximum(0, u + u * x / steps)
    np.testing.assert_allclose(posterior(score, steps), u / u.sum(1, keepdims=True))
    np.testing.assert_allclose(posterior(score), softmax(score, axis=1))


def test_complements():
    # The most likely book has two almost certain supports.
    # An individual fact in a different book has higher marginal weight.
    t = np.array([[0.55, 0.45]])
    prior = np.array([[0, 1.0]])
    whole = np.array([[[0, 0, 0.7], [0, 0, 0.5]]])
    share = np.array([[[0, 0.37, 0.85], [0, 0.49, 0.75]]])
    assert allocate(t, prior, whole, share, 1, [2]).counts[0, 0].tolist() == [2, 0]
    assert allocate(t, prior, whole, share, 0, [1]).counts[0, 0].tolist() == [0, 1]


def test_empty_and_malformed():
    with pytest.raises(ValueError):
        Titles.from_text([[]])
    with pytest.raises(ValueError):
        rewards([[1, 2]], [[0.4, 0.6]])
    with pytest.raises(ValueError):
        rewards([[2, 1]], [[0.5, 0.4]])
    with pytest.raises(ValueError):
        posterior([[np.nan]])
    with pytest.raises(ValueError):
        posterior([[1]], -1)
    with pytest.raises(ValueError):
        allocate([[1]], [[1]], np.ones((1, 1, 2)), np.ones((1, 1, 2)), 0.5, [1])
