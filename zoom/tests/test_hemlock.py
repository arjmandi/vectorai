import numpy as np
import pytest

from src.hemlock import MODES, F, Rows, arithmetic, blocks, order, scatter, starts
from src.pine import visible
from src.poplar import layout
from src.rowan import Input
from src.sequoia import Stage


def prepare(seed, n):
    rng = np.random.default_rng(seed)
    q = [rng.integers(10, 100, int(rng.integers(1, 11))) for _ in range(n)]
    d = [rng.integers(11, 100, int(rng.integers(1, 75))) for _ in range(n)]
    p = Input.make(list(zip(q, d, strict=True)))
    z = rng.random((*visible(p.length).shape, 5)) * visible(p.length)[:, :, None]
    plan = layout(p, z / z.sum(1, keepdims=True), "heat", F)
    w = np.column_stack((p.bill, plan.first.sum(1), plan.final.sum(1)))
    return p, plan, w


@pytest.mark.parametrize("seed", range(64))
def test_positions(seed):
    p, plan, w = prepare(seed, 32)
    rows = [Rows.make(v) for v in w.T]
    x, y, z = rows
    np.testing.assert_array_equal(x.valid, p.valid)
    np.testing.assert_array_equal(y.valid, plan.first)
    np.testing.assert_array_equal(z.valid, plan.final)
    for r in rows:
        np.testing.assert_array_equal(r.index[r.valid], np.arange(r.length.sum()))
        np.testing.assert_array_equal(r.index.ravel()[r.compact], np.arange(r.length.sum()))
    ix = x.cut(plan.early, y)
    j = y.cut(plan.gather, z)
    np.testing.assert_array_equal(p.ids[p.valid][ix], plan.ids[plan.first])
    np.testing.assert_array_equal(x.pos[ix][j], plan.late[plan.final])
    fake = np.random.default_rng(seed).random((*plan.final.shape, 2)).astype("f")
    control = plan.scatter(fake)
    for compact in (True, False):
        out = np.zeros_like(control)
        for group in np.random.default_rng(seed).permutation(32).reshape(4, 8):
            values = fake[group][plan.final[group]] if compact else fake[group]
            sl, reply = scatter(p, group, plan, values, compact)
            out[sl] = reply
        np.testing.assert_array_equal(out, control)


@pytest.mark.parametrize("seed", range(64))
def test_order(seed):
    rng = np.random.default_rng(seed + 101)
    w = np.sort(rng.integers(1, 385, size=(128, 3)), axis=1)[:, ::-1]
    for dynamic in (True, False):
        v = order(w, dynamic)
        first, last = v
        source = np.repeat(first.ravel(), w[first.ravel(), 1])
        offsets = starts(w[:, 1], first)
        new = []
        for ix in last:
            cols = Rows.make(w[ix, 1])
            addresses = cols.link(offsets[ix])
            np.testing.assert_array_equal(source[addresses], np.repeat(ix, cols.length))
            np.testing.assert_array_equal(addresses - offsets[source[addresses]], cols.pos)
            new.extend(addresses)
        assert sorted(new) == list(range(len(source)))
        for compact in (True, False):
            total = 0
            for i, g in enumerate(v):
                s = Stage(w[:, i : i + 2], i, 8, compact)
                ref = s.sorts()["outgoing"] if dynamic else np.argsort(w[:, 0], kind="stable")
                np.testing.assert_array_equal(g.ravel(), ref)
                total += s.work(ref, 32)
            assert total == arithmetic(w, v, compact)


def test_control():
    v = blocks()
    assert len(v) == 4 and all(set(t) == set(MODES) and len(t) == 7 for t in v)
    assert all(v[i] == v[i + 1][::-1] for i in (0, 2))
    with pytest.raises(ValueError):
        Rows.make(np.array([1, 0, 9]))
    with pytest.raises(ValueError):
        Rows.make(np.array([385]))


def test_active():
    mx = pytest.importorskip("mlx.core")
    from src.hemlock_device import execute
    from src.net import Net
    from src.poplar_device import arguments, infer

    net = Net.__new__(Net)
    net.h, net.d, net.eps = 12, 32, 1.0e-5
    net.w = {}
    rng = np.random.default_rng(7441)

    def dense(name, p, q):
        net.w[name + ".weight"] = mx.array(rng.normal(0, p**-0.5, (q, p)).astype("f"))
        net.w[name + ".bias"] = mx.array(rng.normal(0, 0.1, q).astype("f"))

    def norm(k):
        net.w[k + ".weight"] = mx.ones((384,))
        net.w[k + ".bias"] = mx.zeros((384,))

    for u, n in (("word", 128), ("token_type", 2), ("position", 512)):
        net.w["embeddings." + u + "_embeddings.weight"] = mx.array(
            rng.normal(size=(n, 384)).astype("f")
        )
    norm("embeddings.LayerNorm")
    # Sharing matrices keeps a synthetic validation small while exercising all twelve layers.
    for name, p, q in (
        ("attention.self.qkv", 384, 1152),
        ("attention.output.dense", 384, 384),
        ("output.dense", 1536, 384),
        ("intermediate.dense", 384, 1536),
    ):
        dense(name, p, q)
    for name in ("output.LayerNorm", "attention.output.LayerNorm"):
        norm(name)
    for k, value in list(net.w.items()):
        if not k.startswith("embeddings."):
            for i in range(12):
                net.w[f"encoder.layer.{i}." + k] = value
    dense("qa_outputs", 384, 2)
    p, plan, w = prepare(1, 8)
    for path in (None, plan):
        selected = layout(p, None, "full", 1.0) if path is None else plan
        args = arguments(
            p, selected, "omit" if path is None else "both", "full" if path is None else "heat"
        )
        reference = selected.scatter(np.asarray(infer(net, *args)))
        a = w if path is not None else np.repeat(w[:, :1], 3, axis=1)
        for separate in (False, True) if path is not None else (False,):
            for compact in (True, False):
                y, _ = execute(net, p, path, a, order(a, separate, 4), compact, separate)
                keep = p.valid if path is None else p.valid & (path.keep | ~p.doc)
                np.testing.assert_allclose(y[keep], reference[keep], rtol=3.0e-4, atol=6.0e-5)
