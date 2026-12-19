from math import erf

import numpy as np
import pytest

from src.enumeration import Example, Request, arrange
from src.tally_data import batch

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def fake():
    from src.tally_model import Shape

    spec = Shape(8, 2, (1, 2, 3))
    rng = np.random.default_rng(1263)
    model = {}

    def add(key, size, offset=0):
        model[key] = (rng.normal(0, 0.2, size=size) + offset).astype("f")

    def layer(key, a=8, b=8):
        add(key + ".weight", (b, a))
        add(key + ".bias", b)

    def norm(key):
        add(key + ".weight", 8, 1)
        add(key + ".bias", 8)

    add("roberta.embeddings.word_embeddings.weight", (128, 8))
    add("roberta.embeddings.position_embeddings.weight", (64, 8))
    add("roberta.embeddings.token_type_embeddings.weight", (1, 8))
    norm("roberta.embeddings.LayerNorm")
    for i in range(3):
        prefix = f"roberta.encoder.layer.{i}."
        for k in ("key", "query", "value"):
            layer(prefix + "attention.self." + k)
        layer(prefix + "attention.output.dense")
        norm(prefix + "attention.output.LayerNorm")
        layer(prefix + "intermediate.dense", 8, 32)
        layer(prefix + "output.dense", 32, 8)
        norm(prefix + "output.LayerNorm")
    layer("qa_outputs", 8, 2)
    return spec, model


def rows():
    p = []
    tags = []
    for n in (18, 3, 7):
        x = Request(("q",), tuple("a" for _ in range(n)))
        z = arrange([11, 2], [[4 + i, 33] if i % 2 else [83 - i] for i in range(n)], 16, 4)
        p.append(z)
        tags.append(Example(str(n), x, tuple(([1, 2, 0, 1, 1, 2, 2] + [0] * n)[:n])))
    return batch(p, tags)


def reference(raw, b):
    # Independent reference, window by window. No padding or fused operators.
    w = {k.removeprefix("roberta."): v.astype(float) for k, v in raw.items()}

    def project(x, p):
        return x @ w[p + ".weight"].T + w[p + ".bias"]

    def norm(x, p):
        y = x - x.mean(-1, keepdims=True)
        return (
            w[p + ".weight"] * y / np.sqrt((y * y).mean(-1, keepdims=True) + 1e-5) + w[p + ".bias"]
        )

    out = np.zeros((*b.ids.shape, 2))
    for j, row in enumerate(b.ids):
        ids = row[b.visible[j]]
        x = (
            w["embeddings.word_embeddings.weight"][ids]
            + w["embeddings.position_embeddings.weight"][2 : len(ids) + 2]
            + w["embeddings.token_type_embeddings.weight"][0]
        )
        x = norm(x, "embeddings.LayerNorm")
        for i in range(3):
            p = f"encoder.layer.{i}."
            q, k, v = [
                project(x, p + "attention.self." + name) for name in ("query", "key", "value")
            ]
            ctx = []
            for a in range(0, 8, 4):
                t = slice(a, a + 4)
                y = np.exp(q[:, t] @ k[:, t].T / 2.0)
                ctx.append((y / y.sum(-1, keepdims=True)) @ v[:, t])
            u = project(np.concatenate(ctx, axis=1), p + "attention.output.dense")
            x = norm(x + u, p + "attention.output.LayerNorm")
            y = project(x, p + "intermediate.dense")
            u = project(0.5 * y * (1 + np.vectorize(erf)(y / np.sqrt(2))), p + "output.dense")
            x = norm(x + u, p + "output.LayerNorm")
        out[j, : len(ids)] = project(x, "qa_outputs")
    scores = (
        np.stack([out[:, :, 0].ravel()[b.left], out[:, :, 1].ravel()[b.right]], -1)
        - out[b.pieces, 0]
    )
    return np.where(b.valid[:, :, None], scores, 0)


@pytest.mark.parametrize("half", [False, True])
def test_pretrained(half):
    from src.tally_model import architecture, arrays, forward

    spec, raw = fake()
    b = rows()
    data = arrays(b)
    w, freeze = architecture({k: mx.array(v) for k, v in raw.items()}, spec)
    dtype = mx.float16 if half else mx.float32
    out = forward(w, freeze, data, shape=spec, dtype=dtype)
    assert len(out) == 3
    assert np.allclose(reference(raw, b), np.asarray(out[-1][0]), atol=5e-3 if half else 4e-6)
    for k, item in enumerate(out):
        stop = forward(w, freeze, data, shape=spec, dtype=dtype, stop=k + 1)
        assert len(stop) == k + 1
        for a, v in zip(item, stop[-1], strict=True):
            assert np.array_equal(np.asarray(a), np.asarray(v))
    with pytest.raises(ValueError):
        forward(w, freeze, data, shape=spec, stop=4)


@pytest.mark.parametrize("half", [False, True])
def test_all_gradients(half):
    from src.tally_model import architecture, arrays, objective

    spec, raw = fake()
    data = arrays(rows())
    w, freeze = architecture({k: mx.array(v) for k, v in raw.items()}, spec)
    dtype = mx.float16 if half else mx.float32

    def loss(a, seed=None):
        key = mx.random.key(seed) if seed is not None else None
        return objective(a, freeze, data, key, 1 / 3, shape=spec, dtype=dtype)

    (value, terms), g = mx.value_and_grad(loss)(w)
    assert terms.shape == (3, 3) and np.isfinite(np.asarray(terms)).all()
    assert set(g) == set(w)
    assert np.isfinite(float(value)) and float(value) > 0
    assert all(v.dtype == mx.float32 and np.isfinite(np.asarray(v)).all() for v in g.values())
    for name in (
        "count.1.weight",
        "count.2.weight",
        "count.3.weight",
        "encoder.layer.0.attention.self.qkv.weight",
        "encoder.layer.2.output.dense.weight",
        "endpoint.1.weight",
        "endpoint.2.weight",
        "qa_outputs.weight",
    ):
        gradient = np.asarray(g[name])
        assert np.linalg.norm(gradient) > 1e-6
        if not half:
            d = gradient / np.linalg.norm(gradient)
            points = [
                float(loss(w | {name: w[name] + mx.array(d * u)})[0]) for u in (-0.001, 0.001)
            ]
            assert np.isclose(
                (points[1] - points[0]) / 0.002, np.linalg.norm(gradient), rtol=0.005, atol=0.002
            )
    a = float(loss(w, 111)[0])
    assert np.isfinite(a) and float(loss(w, 111)[0]) == a and float(loss(w, 112)[0]) != a


def test_rejected_shape():
    from src.tally_model import Shape

    for args in [(21, 4, (1, 2, 3)), (24, 4, (3, 1, 2)), (24, 4, (2, 3)), (24, 4, (1, 1, 1))]:
        with pytest.raises(ValueError):
            Shape(*args)
