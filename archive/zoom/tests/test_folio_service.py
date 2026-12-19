from dataclasses import fields

import numpy as np
import pytest

from src.folio_handles import Book, Ref, commit, trial

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def test_separated():
    from src.folio_build import Recipe

    assert {x.name for x in fields(Book)} == {"prefix", "repeat"}
    assert commit(dict(a=2, b=4)) == commit(dict(b=4, a=2))
    with pytest.raises(ValueError):
        trial(Ref("dev", 0, "", "", ""))
    with pytest.raises(ValueError):
        Book([1], [])
    with pytest.raises(ValueError):
        Recipe("bad", "wrong", 64)


@pytest.mark.parametrize("n", [1, 2, 7, 128])
def test_local_fields(n):
    from src.folio_local import combine, masked, moments, sample_tail

    rng = np.random.default_rng(9987)
    q = sample_tail(n, 7)
    g, k, h = 4, 67, 13
    x = rng.normal(size=(g, len(q), k))
    y = rng.normal(size=(g, len(q), n))
    v = rng.normal(size=(g, k, h))
    u = rng.normal(size=(g, n, h))
    w = rng.normal(size=(g, k))
    mask = np.where(np.array(q)[:, None] >= np.arange(n)[None, :], 0.0, -np.inf)[None, :, :]

    def a(b):
        return mx.array(b.astype("f"))

    doc = moments(a(x), a(v), a(w))
    suffix = masked(a(y), a(u), a(mask))
    estimate, derivative = combine(doc, suffix)[-2:]

    def both(t):
        full = np.concatenate([t * x + w[:, None, :], t * y + mask], axis=2)
        r = np.exp(full - full.max(2, keepdims=True))
        return (r / r.sum(2, keepdims=True)) @ np.concatenate([v, u], axis=1)

    np.testing.assert_allclose(np.array(estimate), both(1.0), atol=2.0e-6)
    np.testing.assert_allclose(
        np.array(derivative), (both(1.00001) - both(0.99999)) / 0.00002, atol=2.0e-6
    )


def make():
    pytest.importorskip("mlx_lm.models.qwen3")
    from experiments.folio_validate import synthetic
    from src.folio_build import Recipe, construct
    from src.folio_fit import Fit

    mx.random.seed(123)
    net = synthetic(64)
    rng = np.random.default_rng(128726)
    d = Book(rng.integers(0, 256, 96).tolist(), rng.integers(0, 256, 141).tolist())
    opts = [Recipe(name, name, 24) for name in ["trail", "stride", "keydiff", "peak"]] + [
        Recipe(name, "peak", 24, Fit(name)) for name in ["response", "slope", "pair"]
    ]
    return net, construct(net, d, 56, opts, chunk=32, tile=43)


def test_program():
    from src.folio_call import answer
    from src.folio_local import evidence

    net, (mem, raw, meta, bills) = make()
    assert len(mem) == 11
    for name, row in meta.items():
        assert sum(bills[x] for x in row["stages"].split("|")) == row["bill"]
        if name in ("response", "slope", "pair", "peak"):
            assert row["kept"] == 48 and row["stages"].startswith("write|probes|peak|fit_")
        elif name == "blank":
            assert row["kept"] == 8 and row["stages"] == "blank"
    rng = np.random.default_rng(3299)
    tails = [rng.integers(0, 256, h).tolist() for h in [1, 32, 1, 7, 93, 33, 130]]
    out = answer(net, mem, raw, tails, 13652, 2)
    assert len(out) == len(mem) * 2 * len(tails)
    for i in range(len(tails)):
        group = [o for o in out if o["row"] == i]
        results = [{o["name"]: o["logits"] for o in group if o["pass_id"] == r} for r in range(2)]
        assert results[0] == results[1]
        np.testing.assert_allclose(results[0]["full"], results[0]["native"], atol=1.0e-5)
    assert all(c.offset == 96 for c in raw)
    report = evidence(net, mem, tails[-1])
    assert len(report) == 27 and {r["n"] for r in report} == {96}
    assert max(r["joint"] for r in report if r["name"] == "full") == 0


@pytest.mark.parametrize("n", [1, 9, 47])
def test_matches_stock_per_layer(n):
    from src.folio_local import evaluate_bank, request_view, sample_tail
    from src.folio_reader import tokens

    net, (mem, _, _, _) = make()
    h = net.model.embed_tokens(tokens(list(range(n))))
    for layer, b in zip(net.layers, mem["full"], strict=True):
        q, ask = request_view(layer, h, b.offset, 8)
        selection = sample_tail(n, 8)
        y = evaluate_bank(q, ask, b)[-2]
        restored = (
            y.reshape(net.args.num_attention_heads, len(selection), -1)
            .transpose(1, 0, 2)
            .reshape(1, len(selection), -1)
        )
        estimate = layer.self_attn.o_proj(restored)
        expected = layer.self_attn(layer.input_layernorm(h), b.mask(n, 4), b)[
            :, mx.array(selection)
        ]
        np.testing.assert_allclose(np.array(estimate), np.array(expected), atol=3.0e-6)
        h = layer(h, b.mask(n, 4), b)
