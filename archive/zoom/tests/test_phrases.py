import numpy as np
import pytest

from experiments.routing_controls import margin, steepest
from src.phrases import balanced_projection, decode, projection, quantize, spans


def test_query_metric_low_rank_reconstruction():
    rng = np.random.default_rng(515)
    d = rng.normal(size=(125, 96))
    q = rng.normal(size=(400, 96)) * np.linspace(0.1, 2.0, 96)
    A, B, v = projection(d.T @ d, q.T @ q, ridge=0.0)
    assert np.allclose((d @ A) @ (q @ B).T, d @ q.T, atol=1.5e-5)
    for k in [32, 64]:
        score = (d @ A[:, :k]) @ (q @ B[:, :k]).T
        assert np.isclose(np.linalg.norm(d @ q.T - score) ** 2, np.sum(v[k:]), rtol=3e-6)
        X, Y = balanced_projection(A, B, v, k)
        assert np.allclose(d @ X @ (q @ Y).T, score, atol=1.0e-5)


@pytest.mark.parametrize("bits", [4, 8])
def test_band_payload(bits):
    rng = np.random.default_rng(92)
    x = rng.normal(size=(32, 32)).astype("f")
    x[0] = 0
    code, s = quantize(x, bits)
    y = decode(code, s)
    assert np.all(np.abs(x - y) <= s * 0.51 + 1.0e-6)
    assert code.nbytes * 8 == bits * x.size
    assert np.all(y[0] == 0)
    with pytest.raises(ValueError):
        quantize(x, 3)


def test_best_span_respects_passage_boundaries():
    z = np.array([[[0, 6, 2, 4], [12, 0, 9, 10]]], dtype="f")
    offsets = np.array([[0, 1], [2, 4], [5, 11], [12, 13]])
    assert spans(z, offsets, limit=2)[0, :3].tolist() == [2, 11, 15]
    assert spans(z, offsets, limit=3)[0, :3].tolist() == [2, 13, 16]


def test_shortlists_and_stable_normalization():
    a = np.array([[9.0, 8, 7, 0, -1, -2, -3, -5], [3, 2, 1, -1, -1, -1, -1, -1]])
    n = np.array([8, 3])
    assert np.array_equal(steepest(a, n, buffer=0), [3, 1])
    assert np.array_equal(steepest(a, n, buffer=5), [8, 3])
    assert np.array_equal(margin(a, n, delta=0.2), [3, 2])
    assert np.array_equal(margin(27 * a - 14.0, n, delta=0.2), [3, 2])
