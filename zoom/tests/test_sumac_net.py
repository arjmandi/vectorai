import mlx.core as mx
import numpy as np
import pytest

from src.sumac import MODES, combine, evolution, partitions
from src.sumac_data import Memory, Tokens, endpoints
from src.sumac_net import Reader, diffusion, inputs, objective, response


@pytest.fixture(autouse=True)
def cpu():
    mx.set_cache_limit(160 * 1024**2)
    old = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(old)


def test_differential_solution_and_mask():
    rng = np.random.default_rng(99)
    size = 77
    lengths = [1, 4, 18, 53, size]
    data = rng.standard_normal((len(lengths), 2, size, 6)).astype("f")
    mass = np.exp(rng.normal(size=data.shape[:3])).astype("f")
    coef = rng.normal(size=(len(lengths), 2, 4)).astype("f")
    mass *= np.arange(size)[None, None, :] < np.asarray(lengths)[:, None, None]
    for mode in MODES:
        h = response(mx.array(coef), mode)
        y = np.asarray(diffusion(mx.array(data), mx.array(mass), h))
        for i, k in enumerate(lengths):
            assert not y[i, :, k:].any()
            for j in range(2):
                m = mass[i, j, :k]
                u = data[i, j, :k]
                t = coef[i, j].astype(float)
                oracle = (
                    combine(partitions(m) @ u, 1 / (1 + np.exp(-t)))
                    if mode == "direct"
                    else evolution(u, m, np.logaddexp(t, 0), mode)
                )
                np.testing.assert_allclose(y[i, j, :k], oracle, rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(diffusion(mx.array(data), mx.array(mass * 3), h), y, atol=2e-6)


def sample():
    rng = np.random.default_rng(431)

    def data(n):
        size = sum(n)
        t = Tokens(
            rng.normal(size=(size, 384)).astype("f2"),
            rng.integers(1, 20, size, dtype="i"),
            np.r_[0, np.cumsum(n)],
            rng.normal(size=(len(n), 384)).astype("f2") / 20,
        )
        t.verify()
        return t

    g = Memory(data([7, 13]), data([3, 5, 45, 79]))
    return g.inputs(np.array([0, 0, 1, 1]), np.arange(4))


@pytest.mark.parametrize("mode", MODES)
def test_inference_ignores_selection_order_and_padding(mode):
    mx.random.seed(145)
    model = Reader(mode)
    model.eval()
    a = list(sample())
    v, s = map(np.asarray, model(*inputs(a)))
    k = np.array([1, 0, 3, 2])
    a[0][~a[2]] = 19.0
    a[3][~a[5]] = -7.0
    a[1][~a[2]] = 19
    a[4][~a[5]] = 19
    uv, us = map(np.asarray, model(*inputs(tuple(r[k] for r in a))))
    np.testing.assert_allclose(v[k], uv, atol=2e-5)
    np.testing.assert_allclose(s[k], us, atol=2e-5)
    cropped = [r[:2, :8] if i < 3 else r[:2, :16] if i < 6 else r[:2] for i, r in enumerate(a)]
    cv, cs = map(np.asarray, model(*inputs(cropped)))
    np.testing.assert_allclose(v[:2, :16], cv, atol=3e-5)
    np.testing.assert_allclose(s[:2], cs, atol=3e-5)


def test_backpropagates_through_strength_and_mass():
    import mlx.nn as nn

    mx.random.seed(12)
    model = Reader("solve")
    a = sample()
    w = a[5].astype("f")
    w = w / w.sum(1, keepdims=True)
    truth = np.array([1, 0, 0, 1], "f")
    y = (
        mx.array(np.repeat((truth[:, None] * w)[:, :, None], 3, axis=2)),
        mx.array(np.repeat(w[:, :, None], 5, axis=2)),
        mx.array(truth),
    )
    value, g = nn.value_and_grad(model, objective)(model, inputs(a), y)
    assert np.isfinite(value.item())
    for name in ("mass", "strength", "context", "local", "pair"):
        d = np.asarray(g[name]["weight"])
        assert np.isfinite(d).all() and np.abs(d).max() > 1e-8


def test_address_targets_include_partial_words_but_not_truncated_spans():
    slots = np.array([[0, 2], [4, 7], [7, 10]])
    a = np.array([[1, 2], [0, 4], [4, 10], [0, 11], [4, 9], [7, 8], [6, 10], [-1, -1]])
    n = np.array([3, 3, 3, 3, 3, 3, 2, 3])
    np.testing.assert_array_equal(
        endpoints(slots, np.zeros(8, int), n, a),
        [[0, 0], [-1, -1], [1, 2], [-1, -1], [1, 2], [2, 2], [-1, -1], [-1, -1]],
    )
