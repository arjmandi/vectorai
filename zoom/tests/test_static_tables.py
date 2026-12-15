"""Independent dense, sparse and nonlinear pooling on tiny inspectable vocabularies."""

import numpy as np
import pytest
from scipy import sparse

from src.static_tables import Table, bag_of_terms, similarity


@pytest.mark.parametrize("seed", range(19))
@pytest.mark.parametrize("name", ("sse", "shimmer", "potion", "mrl"))
def test_pool(seed, name):
    g = np.random.default_rng(seed)
    t = Table.__new__(Table)
    t.name = name
    vocab = 11
    rows = [[], [1, 2, 1], *[g.integers(0, vocab, size=8).tolist() for i in range(13)]]
    x = bag_of_terms(rows, vocab)
    r = np.array([np.bincount(v, minlength=vocab) for v in rows])
    np.testing.assert_array_equal(x.toarray(), r)
    t.weights = g.normal(size=(11, 6))
    if name == "shimmer":
        t.config = {"length_exponent": 0.6, "k1": 0.9}
        b = abs(g.normal(size=(11, 11)))
        b[b < 0.4] = 0
        t.weights = sparse.csr_matrix(b)
        t.diagonal = np.diag(b)
        t.query = t.diagonal**0.75
        q = np.sqrt(r) * t.query
        s = (r @ b) ** 0.7 / np.maximum(1.0, r @ t.diagonal)[:, None] ** 0.6
        y = s * 1.9 / (s + 0.9)
        np.testing.assert_allclose(t.pool(x, True).toarray(), q, atol=2.0e-6)
        np.testing.assert_allclose(t.pool(x, False).toarray(), y, atol=2.0e-6)
        np.testing.assert_allclose(
            similarity(t.pool(x, True), t.pool(x, False)), q @ y.T, rtol=2.0e-6
        )
    else:
        z = np.stack([t.weights[v].mean(0) if v else np.zeros(6) for v in rows])
        if name == "sse":
            a, b, c = g.normal(size=(3, 6))
            t.layers = {"dyt.beta": a, "dyt.alpha": b, "dyt.bias": c}
            z = a * np.tanh(z * b + c)
        u = z / np.maximum(1.0e-12, np.linalg.norm(z, axis=1, keepdims=True))
        np.testing.assert_allclose(t.pool(x, True), u, atol=1.0e-12)
        np.testing.assert_allclose(
            similarity(t.pool(x, True), t.pool(x, False)), u @ u.T, atol=1.0e-12
        )


def test_empty():
    t = Table.__new__(Table)
    with pytest.raises(ValueError):
        t.encode([])
    assert bag_of_terms([[], []], 5).nnz == 0
