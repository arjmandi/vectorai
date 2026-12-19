from itertools import combinations

import numpy as np
import pytest

from src.reciprocal import Graph


def topology(n, k):
    return [(i, j) for i in range(k) for j in range(i + 1, n)]


@pytest.mark.parametrize("seed", range(48))
def test_dense(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed
    k = int(rng.integers(1, n))
    vertex = topology(n, k)
    p = np.exp(rng.uniform(-12, -0.01, n))
    a, b = np.exp(rng.uniform(-12, -0.01, (2, len(vertex))))
    graph = Graph(p, np.r_[a, b], k)
    rates = np.zeros((n, n))
    incidence = np.zeros((len(vertex), n))
    w = np.empty(len(vertex))
    for ix, (i, j) in enumerate(vertex):
        rates[i, j], rates[j, i] = a[ix], b[ix]
        incidence[ix, i], incidence[ix, j] = -1, 1
        w[ix] = (p[i] * a[ix] * p[j] * b[ix]) ** 0.5
    np.testing.assert_allclose(graph.incoming(), rates.T @ p)
    np.testing.assert_allclose(graph.outward(), rates.sum(1))
    v = rng.normal(size=n)
    for s in (0.0, 0.5, 10.0):
        for kind in ("gradient", "smooth", "flow"):
            if kind == "flow":
                state = graph.flow()
                mat = np.eye(n) + s * (np.diag(rates.sum(1)) - rates.T)
                rhs = p.copy()
            else:
                state = graph.gradient(kind == "smooth")
                mat = np.diag(p) + s * (incidence.T * w) @ incidence
                rhs = p * np.log(p)
                if kind == "gradient":
                    rhs += s * incidence.T @ (w * (np.log(a) - np.log(b)))
            np.testing.assert_allclose(state.apply(v, s), mat @ v, atol=1e-11)
            np.testing.assert_allclose(state.rhs(s), rhs, atol=1e-11)
            x, first, residual = state.solve(s)
            true = np.linalg.solve(mat, rhs)
            np.testing.assert_allclose(x, true, atol=1e-10)
            other = state.start + (rhs - mat @ state.start) / np.diag(mat)
            np.testing.assert_allclose(first, other, atol=1e-11)
            assert residual < 1e-9
            delta = abs(x - first)
            wrong = delta.sum() if kind == "flow" else delta.max()
            assert wrong <= state.error(first, s) + 1e-10
            if kind == "flow":
                assert x.sum() == pytest.approx(p.sum(), abs=1e-10)


@pytest.mark.parametrize("seed", range(16))
def test_unknown_size(seed):
    rng = np.random.default_rng(seed)
    n = seed % 7 + 4
    k = rng.integers(1, n)
    masks = [a for h in range(1, 5) for a in combinations(range(n), h)]
    w = rng.dirichlet(np.ones(len(masks)))
    p = np.zeros(n)
    pairs = np.zeros((n, n))
    for S, prob in zip(masks, w, strict=True):
        p[list(S)] += prob
        for i, j in combinations(S, 2):
            pairs[i, j] += prob / (len(S) - 1)
            pairs[j, i] += prob / (len(S) - 1)
    rates = pairs / p[:, None]
    y = [rates[i, j] for i, j in topology(n, k)]
    b = [rates[j, i] for i, j in topology(n, k)]
    g = Graph(p, y + b, k)
    np.testing.assert_allclose(g.incoming(), p * g.outward())
    for s in (0.5, 20, 100):
        np.testing.assert_allclose(g.flow().solve(s)[0], p)
        np.testing.assert_allclose(g.gradient().solve(s)[0], np.log(p))


def test_invalid():
    for d, p in (([1], [1, 1]), ([1, 0], [1, 1]), ([1, 1], [0, 1])):
        with pytest.raises(ValueError):
            Graph(p, d, 1)
    with pytest.raises(ValueError):
        Graph([1, 1], [1, 2], 1).flow().solve(-0.2)
