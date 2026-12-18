from itertools import combinations

import numpy as np

from src.apricot import ACTIONS, CAT, MAIN, SIZE, TOTAL, details, package, request, route, source


def test_bayes_for_independent_correctness_tests():
    prior = np.array([[0.26, 0.08, 0.19, 0.09, 0.07, 0.07, 0.06, 0.03]])
    true = np.array([0.78, 0.44, 0.88, 0.92, 0.82, 0.16, 0.29, 0.91])
    false = np.array([0.16, 0.22, 0.71, 0.24, 0.73, 0.01, 0.98, 0.08])
    q = prior * true / (prior * true + (1 - prior) * false)
    for k in range(9):
        known = np.arange(8)[None] < k
        obs = source(prior, np.stack([q, q]), known)
        likelihood = np.where(np.eye(9, dtype=bool)[:, :8], true, false)[:, :k].prod(1)
        x = likelihood * np.r_[prior[0], 1 - prior.sum()]
        truth = x[:8] / x.sum()
        np.testing.assert_allclose(obs[1, 0], truth, atol=1e-14)
        np.testing.assert_allclose(obs[-1, 0], truth, atol=1e-14)
        np.testing.assert_array_equal(
            obs, source(prior, np.where(known, np.stack([q, q]), np.nan), known)
        )


def test_upper_value_all_legal_packages():
    rng = np.random.default_rng(719270)
    n = 21
    z = rng.random((3, n, 8))
    mask = rng.random((n, 8)) < 0.4
    site = rng.integers(0, 8, n)
    mask[np.arange(n), site] = False
    v = package(z, site, mask)
    for j in range(len(z)):
        for i, k in enumerate(site):
            available = [s for s in range(8) if not mask[i, s] and k != s]
            scores = [
                z[j, i, [k, *sel]].mean()
                for d in range(len(available) + 1)
                for sel in combinations(available, d)
            ]
            np.testing.assert_allclose(v[j, :, i], [scores[0], max(scores)], atol=1e-15)


def test_same_site_credit_only_for_the_initial_proposal():
    p = np.array([[0.6, 0.2, 0.1, 0.05, 0.01, 0.01, 0.01, 0.01]])
    seen = np.zeros((1, 8), bool)
    z = np.array([0])
    quality = np.array([0.8])
    mask = np.array([[True], [False]])
    out = request(p, np.stack([p, p]), seen, z, z, quality, mask, np.ones((4, 1, 8)))
    np.testing.assert_allclose(out[0, :, :, 0], 0.12)
    np.testing.assert_allclose(out[0, :, :, 1], 0.16)
    np.testing.assert_allclose(out[1], 0.6)
    assert len(ACTIONS) == 2 and SIZE == 47
    assert route(CAT.index(MAIN)) == (3, 0) and route(TOTAL - 1) == (3, 1)
    assert details(TOTAL - 1)["follow"] == "old"
