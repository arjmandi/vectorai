from itertools import product

import numpy as np
import pytest

from src.coincidence import MODES, RATES, columns, effective, enumerate_cuts, positional
from src.coincident_text import Words, encode
from src.library_search import MiniBook


@pytest.mark.parametrize("seed", range(90))
def test_four_orders(seed):
    rng = np.random.default_rng(seed)
    q = rng.integers(-1, 5, 10)
    d = rng.integers(-1, 5, rng.integers(0, 10))
    w = rng.uniform(size=5)
    w[0] = 0.0
    bank = Words(np.array([0, len(d)]), d, w)
    r = np.array([0.0, 0.20, 7.0]) if seed % 3 == 0 else RATES
    x = positional(bank, r)
    expected = enumerate_cuts(q, d, w, r)
    for i, k in enumerate(MODES):
        result = x.read([0, len(q)], q, [[0]], i)[:, 0]
        np.testing.assert_allclose(result[columns(k)], expected[columns(k)], rtol=3e-6, atol=2e-7)
        assert np.all(np.isfinite(result))


@pytest.mark.parametrize("n", range(1, 9))
def test_saturation(n):
    w = np.ones(n)
    v = np.arange(n)
    result = positional(Words([0, n], v, w), np.zeros(3)).read([0, n], v, [[0]])[:, 0]
    pairs = n * (n - 1) / 2.0
    assert result[15] == pairs
    assert result[18] == pairs * (n - 2) / 3.0
    np.testing.assert_allclose(result[19], np.log1p(2**n - 1 - n - pairs), atol=1.0e-6)


@pytest.mark.parametrize(
    "r,n", list(product((0.5, 0.125, 0.0, 0.98), (1, 3, 8, 64, 1000, 1048576)))
)
def test_envelope(r, n):
    forward, backward = effective([r], n)
    for k in (1, 4, 50):
        assert np.exp(-k * forward) <= np.exp(-k * r) + 1e-14
        assert np.exp(-k * r) <= np.exp(-k * backward) + 1e-14
        if n < 100:
            np.testing.assert_allclose(np.exp(-k * forward), (1.0 - r / n) ** (n * k), atol=1e-13)
            np.testing.assert_allclose(np.exp(-k * backward), (1.0 + r / n) ** (-n * k), atol=1e-13)
    with pytest.raises(ValueError):
        effective([n], n)


def test_multiple_candidates(tmp_path):
    docs = [
        "A real white rabbit watches a second rabbit",
        "Moving forward three years",
        "The visitor came to the mad hatter",
    ]
    b = MiniBook.build(docs, {})
    w = Words.compile(b, docs)
    w.save(tmp_path / "bank.npz")
    z = Words.load(tmp_path / "bank.npz")
    qp, qv = encode(["Who visited the mad hatter?", "a white rabbit", ""], b.vocab[1])
    ids = np.array([[2, 1], [0, 2], [1, 1]])
    x = positional(z)
    observed = x.read(qp, qv, ids)
    for i, row in enumerate(ids):
        for r, j in enumerate(row):
            a = enumerate_cuts(qv[qp[i] : qp[i + 1]], z.idx[z.ptr[j] : z.ptr[j + 1]], z.weights)
            np.testing.assert_allclose(observed[:, 2 * i + r], a, atol=1e-6)
    for v in ([-1], [3]):
        with pytest.raises(ValueError):
            x.read([0, 1], [0], [v])
    with pytest.raises(ValueError):
        x.read([0, 2], [0], [[0]])
    with pytest.raises(ValueError):
        x.read([0, 1], [999], [[0]])
    with pytest.raises(ValueError):
        positional(Words([0, 1], [1], [2.5]))


def test_safe_length():
    n = 160
    d = np.r_[np.arange(n), np.arange(n)]
    x = positional(Words([0, len(d)], d, np.ones(n) * 1.5))
    obs = x.read([0, n], np.arange(n), [[0]])
    assert np.isfinite(obs).all() and obs[0, 0] == 80
    np.testing.assert_array_equal(obs, x.read([0, 80], np.arange(80), [[0]]))
