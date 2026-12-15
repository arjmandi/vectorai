from itertools import combinations, product

import numpy as np
import pytest

from src.pivot_law import affinity, balance, geometric, mixture, prepare


def enumerate_star(w, v, r, coef=None):
    k = len(w)
    sets = np.array(list(combinations(range(k), r)))
    ordinary = w[sets].prod(1)
    inclusion = np.zeros(k)
    roots = np.zeros(k)
    edges = np.zeros((k, k))
    geo = np.zeros(k)
    prob = np.zeros((len(sets), r))
    if coef is None:
        coef = np.empty(k)
        for i in range(k):
            chosen = (sets == i).any(1)
            p = ordinary[chosen].sum() / ordinary.sum() / r
            val = sum(v[i, s[s != i]].prod() for s in sets[chosen])
            coef[i] = p / val
    for j, s in enumerate(sets):
        for u, i in enumerate(s):
            others = s[s != i]
            z = coef[i] * v[i, others].prod()
            roots[i] += z
            edges[i, others] += z
            prob[j, u] = z
        inclusion[s] += prob[j].sum() / r
        geo[s] += prob[j].prod() ** (1 / r)
    return inclusion, edges, geo, coef


@pytest.mark.parametrize("seed,r", list(product(range(30), (2, 3, 4))))
def test_enumerated(seed, r):
    rng = np.random.default_rng(seed)
    n = 4 + seed % 5
    x = rng.normal(size=(1, n))
    y = rng.normal(size=(1, n, n))
    w, v = prepare(x, y, gain=float([0.0, 0.5, 1.0, 2.0][seed % 4]))
    steps = (0, 1, 2, 4, 8, 16, 32, 64)
    answer = balance(w, v, r, steps, True)
    base, d, g, c = enumerate_star(w[0], v[0], r)
    np.testing.assert_allclose(answer.coef[0], c)
    np.testing.assert_allclose(answer.law[0, 0], base)
    np.testing.assert_allclose(answer.trace[0, 0, 0], 1.0)
    np.testing.assert_allclose(
        answer.trace[0, 0, 1], np.abs(d - d.T).sum() / (2 * (r - 1)), atol=2.0e-15
    )
    np.testing.assert_allclose(geometric(answer.coef, v, r)[0], g, rtol=1.0e-12)
    z = answer.trace[0, :, 0]
    h = answer.trace[0, :, 2]
    assert np.all(z[1:] <= z[:-1] * (1.0 - h[:-1]) + 3.0e-13)
    assert np.all(z >= g.sum() - 1.0e-12)
    np.testing.assert_allclose(
        affinity(answer.coef, v, r), affinity(answer.coef, answer.adjusted, r), rtol=2.0e-12
    )
    adj, mat, geo, _ = enumerate_star(w[0], answer.adjusted[0], r, c)
    np.testing.assert_allclose(geo, g, rtol=2.0e-12)
    np.testing.assert_allclose(adj.sum(), z[-1])
    np.testing.assert_allclose(adj / adj.sum(), answer.law[0, -1])
    np.testing.assert_allclose(
        answer.trace[0, -1, 1], np.abs(mat - mat.T).sum() / (2 * (r - 1) * adj.sum()), atol=2.0e-15
    )
    if r == 2 or seed % 4 == 0:
        np.testing.assert_allclose(answer.law[0, 1], g / g.sum())
        np.testing.assert_allclose(z[1], g.sum())


@pytest.mark.parametrize("seed", range(30))
def test_law_symmetry(seed):
    rng = np.random.default_rng(seed)
    n = 4 + seed % 9
    x = rng.normal(size=(4, n))
    y = rng.normal(size=(4, n, n))
    c = rng.dirichlet(np.ones(4), 4)
    v, _ = mixture(x, y, c, steps=(0, 1, 4, 16))
    p = rng.permutation(n)
    b, _ = mixture(x[:, p], y[:, p][:, :, p], c, steps=(0, 1, 4, 16))
    for k, item in v.items():
        np.testing.assert_allclose(item[:, p], b[k], rtol=1.0e-12)
    t, _ = mixture(x, y, c, gain=0.0, steps=(0, 1, 4, 16))
    for h in t.values():
        np.testing.assert_allclose(h, t["joint"], rtol=1.0e-11)


def test_wrong_shape():
    x = np.arange(4)[None, :]
    z = np.ones((1, 4, 4))
    with pytest.raises(ValueError):
        prepare(x, z[:, :, :-1])
    with pytest.raises(ValueError):
        mixture(x, z, [[0.25, 0.25, 0.25, 0]])
    with pytest.raises(ValueError):
        balance(x, z, 4, (3, 1))
    with pytest.raises(ValueError):
        balance(x, z, 5, (0,))
    with pytest.raises(ValueError):
        prepare(x, z * np.nan)
