from itertools import product

import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import expm

from src.library_search import MiniBook
from src.source_terms import apply, dictionary, diffuse, learn, length, packed, queries


@pytest.mark.parametrize("seed,penalty,typ", list(product(range(12), (0.25, 1.0, 2.0), ("f", "d"))))
def test_resolvent(seed, penalty, typ):
    rng = np.random.default_rng(seed)
    n, m = 11, 13
    x = rng.uniform(size=(n, m))
    x[x < 0.75] = 0.0
    z = x.astype(typ)
    t = sparse.csr_matrix(z)
    d = rng.normal(size=(n, 4)).astype(typ)
    y = d - d.mean(0)
    goal = np.linalg.solve(z.astype("d").T @ z + np.eye(m) * penalty, z.astype("d").T @ y)
    records = list(learn(t, d, penalty, [1, 3, 7, 11, 15, 32]))
    for row in records:
        a = length(row.h - goal)
        eps = 5e-6 if typ == "f" else 1.0e-12
        assert a <= row.error_bound + eps
        assert length(packed(row.h) - goal) <= row.error_bound + eps + length(packed(row.h) - row.h)
    assert length(records[-1].h - goal) < (2.0e-5 if typ == "f" else 1.0e-11)
    assert records[-1].objective <= records[0].objective + 1e-10
    q = sparse.csr_matrix(rng.normal(size=(4, m)).astype("f"))
    h = packed(records[-1].h)
    np.testing.assert_array_equal(apply(q, h), q @ h.astype("f"))


@pytest.mark.parametrize("seed", range(19))
def test_continuous(seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(7, 5)) / 2.0
    t = sparse.csr_matrix(z)
    d = rng.normal(size=(7, 4))
    a = z.T @ z + np.eye(z.shape[1])
    rhs = z.T @ (d - d.mean(0))
    y = np.linalg.solve(a, rhs)
    target = (np.eye(len(a)) - expm(-a * 0.4)) @ y
    old = np.inf
    for steps in (4, 16, 64, 256):
        r = diffuse(t, d, 1.0, 0.4, steps)
        e = length(r - target)
        assert e < old
        old = e
    assert e <= 0.003


def test_book():
    s = ["my own bicycle", "short bicycle wheels", "short season", "A different street"]
    b = MiniBook.build(s, {})
    a = dictionary(b.saved["tfidf"])
    q = queries(b, s + ["extraneous"])
    np.testing.assert_allclose(a.toarray(), q.toarray()[: len(s)], atol=2.0e-7)
    assert not q[-1].nnz
    z = np.ones((len(s), 3))
    h = list(learn(a, z, 1.0, [1, 2]))
    assert length(h[-1].h) == 0
    assert apply(q, h[-1].h).shape == (5, 3)


def test_errors():
    x = sparse.eye(3, format="csr")
    for steps in ([], [1, 0], [1, 1], [1.5]):
        with pytest.raises(ValueError):
            list(learn(x, np.eye(3), 1.0, steps))
    with pytest.raises(ValueError):
        list(learn(x, np.eye(3), 0.0, [1]))
    with pytest.raises(ValueError):
        apply(x, np.eye(2))
