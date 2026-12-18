from itertools import combinations

import mlx.core as mx
import numpy as np

from src.lobelia_net import margins, risks


def test_change_margin_oracle_with_masked_labels():
    rng = np.random.default_rng(744)
    x = rng.normal(size=(8, 5, 3)).astype("f")
    y = np.array([0, 2, 1, -1, 1, 1, 0, 2], "i")
    valid = np.zeros((2, 4, 4), bool)
    truth = []
    for group in range(2):
        for a, b in combinations(range(4), 2):
            i, j = 4 * group + a, 4 * group + b
            if min(y[i], y[j]) < 0 or y[i] == y[j] or (i, j) == (0, 2):
                continue
            valid[group, a, b] = True
            d = []
            for left, right in ((0, 0), (1 + b, 1 + a)):
                z = x[i, left] - x[j, right]
                d.append((z[y[i]] - z[y[j]]) / 2)
            truth.append([-d[0], d[1] - d[0]])
    ref = np.logaddexp(np.asarray(truth), 0.0).mean(0)
    with mx.stream(mx.cpu):
        a, b, c = map(mx.array, (x, y, valid))
        z = risks(a, b, c)
        assert np.allclose(np.array(z)[2:], ref, atol=1e-6)
        assert np.array_equal(np.array(risks(a, b, mx.zeros_like(c)))[2:], np.zeros(2))
        u = mx.arange(3)[None, :] == b[:, None]
        v = a[:, 1:]
        assert np.allclose(
            np.asarray(margins(v, u)),
            np.asarray(margins(v + mx.array([2.0, -3.0, 1.0]), u)),
            atol=1e-6,
        )
        g = np.asarray(mx.grad(lambda value: risks(value, b, c).sum())(a))
        assert np.isfinite(g).all() and (g[3] == 0).all()
        assert (g[:, 1:] != 0).any()


def test_visibility_integral_endpoints():
    rng = np.random.default_rng(145)
    values = rng.normal(size=(12, 16, 5))
    visible = rng.random((12, 16)) < 0.4
    visible[:, 0] = False
    p = np.exp(rng.normal(size=visible.shape))
    w0, w1 = p * ~visible, p * visible
    a, b = w0.sum(1), w1.sum(1)
    v0, v1 = [np.einsum("hn,hnd->hd", z, values) for z in (w0, w1)]
    direct = (v0 + v1) / (a + b)[:, None] - v0 / a[:, None]
    x, w = np.polynomial.legendre.leggauss(48)
    nodes = (1 + x) / 2
    factor = (w[:, None] / 2 / (a[None, :] + nodes[:, None] * b[None, :]) ** 2).sum(0)
    assert np.allclose(
        direct, (a[:, None] * v1 - b[:, None] * v0) * factor[:, None], atol=1e-12, rtol=0.0
    )
