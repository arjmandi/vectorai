import itertools

import numpy as np
import pytest
from scipy.special import softmax

from src.edit_graph import Paths
from src.path_regression import gram, moments, ridge


@pytest.mark.parametrize("seed", range(121))
def test_laws(seed):
    r = np.random.default_rng(seed)
    n, m, k = map(int, r.integers(1, 9, 3))
    a, b = r.random((n, m)) < 0.4, r.random((m, k)) < 0.4
    a[0, 0] = b[0, 0] = True
    g = Paths(a, b)
    x = [r.normal(size=(size, 4)) for size in g.size]
    y = [r.random(size=j) for j in g.size]
    z = [r.normal(size=j) * 7 for j in g.size]
    for free in [True, False]:
        trip = [
            (i, j, h)
            for i, j, h in itertools.product(range(n), range(m), range(k))
            if free or (a[i, j] and b[j, h])
        ]
        e = softmax([sum(v[s] for s, v in zip(p, z, strict=True)) for p in trip])
        items = np.stack([sum(v[s] for s, v in zip(p, x, strict=True)) for p in trip])

        def direct(t, e=e):
            mu = e @ t
            return mu, ((t - mu).T * e) @ (t - mu)

        m1, m2 = moments(g, x, z, free)
        a1, a2 = direct(items)
        assert np.allclose(m1, a1, atol=1.0e-10) and np.allclose(m2, a2, atol=1.0e-10)
        pair = np.stack(
            [
                np.r_[
                    np.concatenate([v[s] for s, v in zip(p, x, strict=True)]),
                    sum(v[s] for s, v in zip(p, y, strict=True)),
                ]
                for p in trip
            ]
        )
        mat = gram(g, x, y, z, free)
        assert np.allclose(mat, direct(pair)[1], atol=1.0e-10)


def test_likelihood():
    g = Paths(np.ones((4, 5), bool), np.ones((5, 4), bool))
    r = np.random.default_rng(1284)
    x = [r.normal(size=(j, 2)) for j in g.size]
    beta = r.normal(size=(3, 2))
    y = [z @ w + 3.1 for z, w in zip(x, beta, strict=True)]
    assert np.allclose(ridge(gram(g, x, y), 1.0e-9), beta.ravel(), atol=1.0e-6)
