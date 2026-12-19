from types import SimpleNamespace

import numpy as np
import pytest

from src.fable_encoder import unit
from src.grove import CELLS, DIM, SCALES, encode_query, grid, normalized, partition, write_book
from src.grove_code import BYTES, DEPTH, certificate, decode, encode, norm_hi
from src.grove_profile import density, primitive, profile, select
from src.guten import Shelf
from src.pool import encode as previous
from tests.test_pool import Engine


@pytest.mark.parametrize("sizes", [(1, 1), (3, 21), (9, 17), (91, 96), (13, 1233)])
def test_fractional_decomposition(sizes):
    s = Shelf.build([" ".join(["m"] * n) for n in sizes])
    at = np.repeat(np.arange(s.n), 1 + np.arange(s.n) % 3)
    z = partition(s, at)
    data, ids, (i, j) = grid([z], [0], len(at) + 2)
    assert np.array_equal(data.sum(1)[0], np.r_[0, np.ones(len(at)), 0])
    result = np.zeros((len(s.lo) * CELLS, len(at) + 2))
    result[ids] = data[i, j]
    for part, (a, b) in enumerate(zip(s.left, s.right, strict=True)):
        for t in range(CELLS):
            lo = a + (b - a) * t / CELLS
            hi = a + (b - a) * (t + 1) / CELLS
            expected = np.maximum(0, np.minimum(at + 1, hi) - np.maximum(at, lo))
            assert np.array_equal(expected, result[part * CELLS + t, 1:-1])


def test_chunk_splits_and_offsets():
    net = Engine()
    net.name = "bekko"
    s = Shelf.build(["First token!", "A cat walked through the forest. " * 182])
    raw, cells, bill = write_book(net, s)
    p, c, ref = previous(net, s.chunks, s)
    assert np.array_equal(raw["passage"], p) and np.array_equal(raw["child"], c)
    assert bill["chunks"] == ref["chunks"] > 2
    q = ["here", "a much longer line to break. " * 102]
    a, stats = encode_query(net, q)
    z, _, b = previous(net, q)
    assert np.array_equal(a.pooled, z) and stats["pieces"] == b["pieces"]
    assert np.array_equal(a.count, np.array([sum(not x.isspace() for x in t) for t in q]))
    for r in SCALES:
        x, missing = normalized(cells, raw["child"], r)
        assert not missing and x.shape == (len(s.lo), r, DIM)
        y, missing = normalized(0 * cells, raw["child"], r)
        assert missing == len(y) * r and (y == raw["child"][:, None]).all()


def sample(rng, n, k, d=DIM):
    return unit(rng.normal(size=(n, k, d))).astype("f2")


@pytest.mark.parametrize("start", [True, False])
@pytest.mark.parametrize("depth", [1, 2, 4])
def test_bitplanes(start, depth):
    rng = np.random.default_rng(280)
    n = 218
    x = sample(rng, n, CELLS)
    anchor = sample(rng, n, 1)[:, 0] if start else np.zeros((n, DIM), "f2")
    v = encode(x, anchor, depth)
    assert v.bytes(depth) == n * CELLS * depth * BYTES == v.signs.nbytes + v.scale.nbytes
    for level in range(depth + 1):
        a = decode(v, anchor, level)
        assert np.array_equal(v.bound[..., level], norm_hi(a - x))
        if level == 0:
            continue
        b = decode(v, anchor, level - 1)
        assert ((np.square(a - x)).sum(-1) <= (np.square(b - x)).sum(-1)).all()
        assert np.array_equal(np.sign(a - b), np.where(x >= b, 1, -1))
    i = rng.integers(n, size=(17, 31))
    q = unit(rng.normal(size=(17, DIM))).astype("d")
    r = certificate(x[i], anchor[i], q, v.subset(i))
    assert len(r) == depth + 1 and r[0]["read"] == 0 and r[-1]["squared"] >= 0
    assert all(t["cells"] == 17 * 31 * CELLS for t in r)
    assert all(r[j]["alive"] == r[j + 1]["read"] for j in range(depth))


def test_ties_and_tiny_changes():
    a = np.zeros((2, 1, DIM), "f2")
    a[:, :, 0] = 1
    x = a.repeat(CELLS, axis=1)
    x[1, 2, 10] = np.nextafter(np.float16(0), np.float16(1))
    z = encode(x, a[:, 0])
    i = np.arange(2)[None]
    q = np.zeros((1, DIM))
    q[0, 10] = 1
    r = certificate(x[i], a[i, 0], q, z.subset(i))
    assert r[-1]["alive"] == CELLS * 2 and r[-1]["correct"] == 1
    assert all(t["vector_squared"] == r[0]["vector_squared"] for t in r)


def test_dominant_and_order():
    rng = np.random.default_rng(123)
    target = sample(rng, 5, CELLS)
    target.fill(0)
    target[:, :, 0] = -1
    target[:, 2, 0] = 1
    a = np.zeros((5, DIM), "f2")
    code = encode(target, a, DEPTH)
    q = np.zeros((1, DIM))
    q[:, 0] = 1
    r = certificate(target[None], a[None], q, code.subset(np.arange(5)[None]))
    assert r[1]["correct"] == 5


@pytest.mark.parametrize("m", SCALES)
def test_projection_and_integral(m):
    rng = np.random.default_rng(550)
    h = sample(rng, 2 * 5, m).reshape(2, 5, m, DIM)
    req = SimpleNamespace(
        pooled=sample(rng, 2, 1)[:, 0],
        tokens=sample(rng, 2, 11).astype("f"),
        count=np.array([5, 11]),
    )
    z = profile(h, req)
    for i, c in enumerate(req.count):
        t = np.einsum("nd,krd->nkr", req.tokens[i, :c], h[i].astype("f"))
        assert np.allclose(t.max(-1).mean(0), z[i, :, 3, 0], atol=2e-6)
    p = density(z)
    assert np.allclose(p.sum(-1), 1)
    if m == CELLS:
        w = select({"eight": z}, "shuffled")
        assert np.array_equal(np.sort(w, axis=-1), np.sort(z, axis=-1))
    y = p.reshape(-1, m)
    a = np.arange(10)
    b = a + np.arange(1, 11)
    t = np.tile(np.arange(-1, 30), (10, 1))
    f = primitive(y, a, b, t)
    assert np.all(np.diff(f, axis=1) >= -1e-14)
    assert np.allclose(f[:, 0], 0) and np.allclose(f[:, -1], 1)
    for i in range(len(y)):
        lo = a[i] + np.arange(m) * (b[i] - a[i]) / m
        size = (b[i] - a[i]) / m
        assert np.allclose(f[i], np.clip((t[i, :, None] - lo) / size, 0, 1) @ y[i])
