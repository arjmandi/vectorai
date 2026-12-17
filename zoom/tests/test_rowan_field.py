import numpy as np
import pytest

from src.rowan import Input, response, retain


def tiny(mx, seed):
    from src.net import Net

    net = object.__new__(Net)
    net.h = 2
    net.d = 8
    net.dtype = mx.float32
    net.eps = 1.0e-5
    net.layers = 12
    net.name = "reader"
    net.pad = 0
    d = net.h * net.d
    rng = np.random.default_rng(seed)
    net.w = {}

    def sample(rows, cols):
        return mx.array(rng.normal(size=(rows, cols), scale=0.085).astype("f"))

    def linear(name, n, m):
        net.w[name + ".weight"] = sample(m, n)
        net.w[name + ".bias"] = mx.zeros(m)

    def norm(name):
        net.w[name + ".weight"] = mx.ones(d)
        net.w[name + ".bias"] = mx.zeros(d)

    for k, n in [("word", 256), ("position", 48), ("token_type", 2)]:
        net.w[f"embeddings.{k}_embeddings.weight"] = sample(n, d)
    norm("embeddings.LayerNorm")
    for j in range(net.layers):
        p = f"encoder.layer.{j}."
        linear(p + "attention.self.qkv", d, 3 * d)
        linear(p + "attention.output.dense", d, d)
        norm(p + "attention.output.LayerNorm")
        linear(p + "intermediate.dense", d, d * 2)
        linear(p + "output.dense", d * 2, d)
        norm(p + "output.LayerNorm")
    linear("qa_outputs", d, 2)
    return net


@pytest.mark.parametrize("seed", range(5))
def test_derivative(seed):
    mx = pytest.importorskip("mlx.core")
    from src.rowan_field import full, reference, shortened

    rng = np.random.default_rng(seed + 28456)
    with mx.stream(mx.cpu):
        net = tiny(mx, seed)
        pack = Input.make([([4, 3], [5, 4, 7, 8, 2, 6, 9, 10, 9, 18]), ([9, 17, 14], [1, 2, 3])])
        value, logits, attention, g = reference(net, pack)
        h = 0.02
        direction = rng.uniform(-1, 1, g.shape) * pack.doc[:, None, :]
        d = (direction * g).sum((1, 2))
        upper = reference(net, pack, h * direction, False)[1]
        lower = reference(net, pack, -h * direction, False)[1]
        fd = (response(upper, pack.doc)[0] - response(lower, pack.doc)[0]) / (2 * h)
        np.testing.assert_allclose(value, response(logits, pack.doc)[0], atol=2.0e-6)
        np.testing.assert_allclose(fd, d, rtol=1.0e-3, atol=8.0e-5)
        np.testing.assert_allclose(g.sum(2), 0.0, atol=2.0e-6)
        np.testing.assert_allclose(attention.sum(1), pack.bill * net.layers * net.h, atol=0.0002)
        np.testing.assert_allclose(net.predict(pack.ids, pack.types), logits, atol=1.0e-5)
        keep = retain(rng.random(pack.ids.shape), pack.doc, 0.45)
        drop = pack.doc & ~keep
        long = full(net, pack, -1.0e4 * drop)
        short = shortened(net, pack, keep)
        live = pack.valid & ~drop
        np.testing.assert_allclose(long[live], short[live], atol=1.0e-5)
        np.testing.assert_allclose(pack.choose(long, keep), pack.choose(short, keep), atol=1.0e-5)
