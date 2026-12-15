import numpy as np
import pytest

from src.bounded_pair import residual, simulate, solve
from src.bridges import features


@pytest.mark.parametrize("seed", range(8))
def test_exact_without_first_read(seed):
    rng = np.random.default_rng(seed)
    prior = -np.sort(rng.integers(0, 20, size=(110, 6)).astype("d"), axis=1)
    n = rng.integers(1, 7, len(prior))
    lim = 3.0
    score = rng.normal(size=prior.shape)
    for shape in ("tanh", "clip", "log"):
        v = simulate(prior, score, n, lim, scale=2.0, center=0.0, shape=shape)
        assert np.all(v.upper_gap >= 0)
        assert np.array_equal(v.reads == 0, (n == 1) | (prior[:, 0] - prior[:, 1] >= lim))
        assert np.all(v.reads <= n)
        used = []

        def read(i, j, shape=shape, used=used):
            used.extend(zip(i, j, strict=True))
            return residual(score[i, j], lim, 2.0, 0.0, shape)

        b = solve(prior, n, read, lim, schedule=(2, 6))
        assert np.array_equal(v.winner, b.winner)
        assert len(set(used)) == len(used) == b.reads.sum()
        assert np.all(v.reads <= b.reads)
    with pytest.raises(ValueError):
        solve(prior, n, lambda i, j: np.ones(len(i)), lim)
    with pytest.raises(ValueError):
        solve(prior, n, lambda i, j: np.full(len(i), -4), lim)


def test_ties_and_all_zero_cost():
    s = np.array([[4.0, 4.0, 2.0], [10.0, 8.0, 6.0], [6.0, 5.0, 5.0]])
    n = np.array([3, 3, 3])
    v = solve(s, n, lambda i, j: -2 * np.ones(len(i)), 2.0)
    assert np.all(v.winner == 0)
    assert np.array_equal(v.reads, [2, 0, 3])
    assert np.all(solve(s, n, lambda i, j: None, 0).reads == 0)


def test_pairs_independent_of_permutation():
    titles = ["Mira", "First crossing", "South entrance", "Tom (name)"]
    texts = [
        "Mira wrote First Crossing.",
        "First Crossing is a novel by Mira.",
        "South Entrance is a town.",
        "Tom is a given name.",
    ]
    q = "Who wrote the novel about the crossing?"
    z, a, b, ij = features(q, titles, texts)
    p = np.array([1, 3, 0, 2])
    w, c, d, kl = features(q, [titles[j] for j in p], [texts[j] for j in p])
    np.testing.assert_allclose(z[p], w, atol=2e-6)
    for k, pair in enumerate(p[kl]):
        r = np.flatnonzero(np.all(ij == np.sort(pair), axis=1))[0]
        np.testing.assert_allclose(c[k], a[r], atol=2e-6)
        np.testing.assert_allclose(d[k], b[r], atol=2e-6)
