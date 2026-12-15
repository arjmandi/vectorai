from itertools import product

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.sparse import csr_matrix

from src.motif_walk import Network, coefficients, displays, gradient, spread, visibility, weighted
from src.motifs import Material
from src.native import extension


@pytest.mark.parametrize("seed", range(32))
def test_spread_at_finite_resolution_matches_dense_system(seed):
    rng = np.random.default_rng(seed)
    n, m = rng.integers(3, 14, size=2)
    word = rng.integers(0, 4, (n, m))
    counts = (word > 0).sum(0)
    subset = rng.permutation(n)[: rng.integers(1, n + 1)]
    a = weighted(csr_matrix(word[subset]), counts, counts, rng.random(m), rng.random(m) > 0.6, n)
    start = rng.dirichlet(np.ones(len(subset)))
    trace = a.trace(start)
    assert np.min(trace) >= 0
    answer = spread(trace[None], [0, 1.0, 3.0, 9.0])[0]
    for c in range(trace.shape[-1]):
        p = a.dense(c)
        assert np.min(p) > -1e-12
        np.testing.assert_array_equal(np.diag(p)[:-1], 0)
        np.testing.assert_allclose(p.sum(0), 1)
        full = np.r_[start, 0.0]
        state = full.copy()
        for v in trace[..., c]:
            np.testing.assert_allclose(v, state[:-1], atol=2e-14)
            state = p @ state
        for u, t in enumerate((0, 1.0, 3.0, 9.0)):
            exact = expm(t * (p - np.eye(len(p)))) @ full
            assert np.abs(exact[:-1] - answer[u, :, c]).sum() <= coefficients(t)[1] + 2.0e-13


def test_a_jump_outside_the_candidates_is_paid():
    a = csr_matrix([[1, 0], [1, 1], [0, 0]], dtype="f")
    h = weighted(a, np.array([3, 1]), np.array([3, 1]), np.ones(2), np.ones(2), 4)
    t = h.trace(np.array([1.0, 0.0, 0.0]), 3)
    np.testing.assert_allclose(t[:, :, 0], [[1, 0, 0], [0, 0.5, 0], [0.25, 0, 0], [0, 0.125, 0]])
    assert np.all(t[:, 2] == 0)


def test_no_bridge_terminates():
    x = csr_matrix(np.ones((4, 2)))
    h = weighted(x, np.array([4, 4]), np.array([4, 4]), np.ones(2), np.ones(2), 4)
    t = h.trace(np.array([1.0, 0.0, 0.0, 0.0]), 4)
    np.testing.assert_array_equal(t[1:], 0)


@pytest.mark.parametrize("seed", range(8))
def test_question_order_equivariance(seed):
    rng = np.random.default_rng(seed)
    docs = [
        f"Tom climbs {i} trees beside Casey. "
        + ("Sam catches Tom. " if i % 2 else "A river. ")
        + ("There is music." if i < 9 else "Outside boats.")
        for i in range(24)
    ]
    network = Network(docs)
    rank = rng.permutation(len(docs))[:17]
    s = rng.normal(size=len(rank))
    q = "Where was Tom?"
    terms, _, present, mask = Material.from_text(docs).search(q, rank, s, 10)
    logits = rng.normal(size=len(terms))
    prev, k = network.walk(rank, s, mask, terms, logits, present, q)
    perm = rng.permutation(len(rank))
    new, j = network.walk(rank[perm], s[perm], mask[:, perm], terms, logits, present, q)
    np.testing.assert_allclose(new, prev[:, :, perm], atol=1.0e-14)
    assert k == j and displays(prev).shape == (len(rank), 6, 3, 4)


@pytest.mark.parametrize("n", range(1, 8))
def test_finish_gradient_including_boundaries(n):
    hits = np.array(list(product([False, True], repeat=n)))
    for p in (np.linspace(0, 1, n), np.ones(n), np.zeros(n), np.full(n, 0.05)):
        g = gradient(hits, p)
        for k in range(n):

            def value(t, p=p, k=k):
                z = p.copy()
                z[k] = t
                return np.where(hits, z, 1).prod(1)

            np.testing.assert_allclose(g[:, k], value(1) - value(0), atol=1e-15)
    p = visibility(512, 32)
    assert (np.diff(p) < 0).all() and p[31] > 0.5 > p[32]


@pytest.mark.parametrize(
    "args",
    [
        ([0, 1, 1], [2], [1], [[1.0]], [[0.5], [0.5]], 3),
        ([0, 1, 1], [0], [1], [[1.0]], [[0.5], [0.5]], 130),
        ([0, 1, 2], [0, 0], [0], [[1.0], [1.0]], [[0.5], [0.5]], 2),
        ([0, 1, 2], [0, 0], [1], [[1.0], [2.0]], [[0.5], [0.5]], 2),
        ([0, 2, 2], [0, 0], [1], [[1.0], [1.0]], [[0.5], [0.5]], 2),
        ([0, 2, 1], [0], [1], [[1.0]], [[0.5], [0.5]], 2),
    ],
)
def test_reject_invalid_native_arrays(args):
    with pytest.raises(ValueError):
        extension("motif_walk").solve(*args)
