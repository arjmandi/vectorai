from types import SimpleNamespace

import numpy as np
import pytest

from src.last import CUTS, RULES, Route
from src.last_live import Coarse, Fine, Full, best, execute, median3, query
from src.vertex_data import D, N
from src.vertex_packet import Expanded, Record
from src.vertex_support import Index, combine, direct
from src.vertex_texture import Texture, write_words


@pytest.fixture(scope="module")
def record():
    rng = np.random.default_rng(974)
    p = np.r_[0, np.cumsum(rng.integers(3, 125, 83))]
    z = rng.integers(112, 164, p[-1], dtype="u2")
    z[p[:-1]] = 101
    z[p[1:] - 1] = 102
    z[p[:-1] + 1] = 2
    a = rng.normal(0, 0.07, (p[-1], D)).astype("f")
    q = rng.normal(0, 0.1, (N, D)).astype("f")
    d = combine(a, p, z)
    u = np.linalg.qr(rng.normal(size=(D, D)))[0].astype("f")
    atlas = SimpleNamespace(
        context=u, tangent=np.full(D, 0.072, "f"), axis=u[0], anchor=d.anchor.mean(0)
    )

    def make(width, extra):
        raw = write_words(d, d.vectors, atlas, width)
        tex = Texture(raw, len(d.slots), width)
        r = (len(p) - 1, d.vectors, d.groups, d.slots)
        mark = d.marker if extra else None
        if width <= 1:
            body = Index(*r, atlas.axis, tex.offsets(slice(None)) if width else None, mark)
        else:
            body = Expanded(*r, atlas, tex, mark)
        return Record(len(a), len(p) - 1, None, body, d.anchor, d.marker[:, 5], u[1], b"")

    return make, q, a, p


@pytest.mark.parametrize("extra", [True, False])
@pytest.mark.parametrize("width", [0, 1, 3, 7, 10, 11, 12, 13, 14])
def test_prepared(record, width, extra):
    make, q, _, _ = record
    b = make(width, extra)
    y = b.evaluate(q[None, :, :]).value[0]
    if width > 1:
        for bits in (4, 8):
            f = Fine(b, bits)
            assert f.size > 0
            np.testing.assert_allclose(f.full(q), y, rtol=0, atol=2e-7)
            k = np.array([35, 0, 15, 82, 2, 2, 37], "i")
            fresh = f.prepare(q)
            np.testing.assert_array_equal(f.full(q)[k], fresh.read(k))
            k[-1] = 83
            with pytest.raises(ValueError):
                fresh.read(k)
    else:
        f = Coarse(b)
        assert f.size > 0
        np.testing.assert_allclose(f.full(q), y, rtol=0, atol=1e-14)
        with pytest.raises(ValueError):
            Fine(b)


def test_full(record):
    _, q, a, p = record
    y = direct(q[None], a, p, False).value[0]
    g = Full(a, p)
    for k in [1, 2, 8, 50, 100]:
        np.testing.assert_allclose(g.full(q, k), y, rtol=0, atol=1e-7)
    j = np.array([80, 81, 3, 5, 0, 0, 37], "i")
    np.testing.assert_allclose(g.prepare(q).read(j), y[j], rtol=0, atol=1e-7)
    j[-1] = -1
    with pytest.raises(ValueError):
        g.prepare(q).read(j)


@pytest.mark.parametrize("dtype", ["f", "d"])
def test_sort(dtype):
    rng = np.random.default_rng(5272)
    y = rng.integers(0, 5, 451).astype(dtype)
    for j in [1, 3, 450, 50, 451]:
        np.testing.assert_array_equal(best(y, j), np.argsort(-y, kind="stable")[:j])
    for n in (0, 452):
        with pytest.raises(ValueError):
            best(y, n)
    y[-1] = np.inf
    with pytest.raises(ValueError):
        best(y, 4)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("k", CUTS)
def test_walk(rule, k):
    rng = np.random.default_rng(71246)
    for n in [32, 37, 432]:
        for _ in range(7):
            cheap = rng.integers(0, 10, n).astype(float)
            fine = rng.integers(-2, 8, n).astype(float) + cheap
            truth = Route(cheap, fine)
            for price in (-np.inf, 0, 0.3, 1.3, 2.1, np.inf):
                opened = []

                def read(ids, opened=opened, fine=fine):
                    opened.extend(ids.tolist())
                    return fine[ids]

                y = execute(cheap, SimpleNamespace(read=read), k, rule, price)
                a = truth.walk(k, rule, price)
                assert a == y
                np.testing.assert_array_equal(opened, truth.order[: y.depth])


def test_reject():
    for q in (np.ones((N, D)), np.zeros((1, D), "f"), np.full((N, D), np.inf, "f")):
        with pytest.raises(ValueError):
            query(q)
    for row in np.random.default_rng(774).integers(-2, 3, (200, 3)):
        assert median3(*row) == np.median(row)
