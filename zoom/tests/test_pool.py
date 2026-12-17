import re
from types import SimpleNamespace

import numpy as np
import pytest

from src.fable_encoder import unit
from src.guten import Shelf
from src.pool import (
    DIM,
    PLANS,
    encode,
    lift,
    locations,
    memory,
    merge,
    pack,
    plan,
    query,
    ranges,
    split,
    write_book,
)


class Tokens:
    def encode_batch(self, texts, add_special_tokens):
        assert not add_special_tokens
        out = []
        for t in texts:
            hits = list(re.finditer(r"\s*\S", t))
            out.append(
                SimpleNamespace(
                    offsets=[m.span() for m in hits], ids=[ord(m.group()[-1]) % 113 for m in hits]
                )
            )
        return out


class Engine:
    name = "micro"

    def __init__(self):
        self.t = Tokens()
        self.w = np.random.default_rng(42).standard_normal((113, DIM)).astype("f")

    def hidden(self, x, length):
        h = self.w[x]
        mask = np.arange(x.shape[-1])[None, :] < length[:, None]
        return h, (h * mask[:, :, None]).sum(1) / length[:, None]

    @staticmethod
    def regions(states, mask):
        return mask @ states


@pytest.mark.parametrize(
    "n,m",
    [
        (1, 3),
        (4, 4),
        (24, 17),
        (509, 512),
        (510, 512),
        (511, 512),
        (1511, 512),
        (2047, 2048),
        (12345, 2000),
    ],
)
def test_split(n, m):
    r = list(ranges(n, m))
    assert len(r) == (n + m - 3) // (m - 2)
    assert all(1 <= b - a <= m - 2 for a, b in r)
    x = list(range(n))
    parts = list(split(6, x, 80, 74, m, [(1, 0, n), (2, n // 2, n)]))
    assert [v for a in parts for v in a.tokens[1:-1]] == x
    for j in (1, 2):
        actual = [v for e in parts for k, a, b in e.slices if k == j for v in e.tokens[a:b]]
        assert actual == x[(0 if j == 1 else n // 2) :]


def book():
    return Shelf.build(
        ["A", " ".join(["D ot"] * 123), "  ".join(["xth yzijt"] * 341), " Ω!", "  bear  ".strip()]
    )


def test_integrals():
    s = book()
    z = Engine()
    p, y, info = encode(z, s.chunks, s)
    assert info["links"] > len(s.lo) and info["chunks"] > len(p)
    truth = []
    for j in range(len(s.lo)):
        v = z.t.encode_batch([s.local(j)], False)[0]
        truth.append(z.w[v.ids].astype("d").sum(0))
    assert np.allclose(y, unit(truth), atol=1.6e-4)
    for k, t in enumerate(s.chunks):
        v = z.t.encode_batch([t], False)[0]
        q = z.w[[101, *v.ids, 102]]
        if len(q) <= 512:
            assert np.allclose(p[k], unit(q.mean(axis=0)[None])[0], atol=1.6e-4)
    assert np.array_equal(query(z, s.chunks)[0], p)


def test_full():
    s = book()
    z = Engine()
    v, t = write_book(z, s, False)
    u, c = write_book(z, s, True)
    assert all(np.array_equal(v[k], u[k]) for k in v)
    assert t["retained"] == c["retained"] == DIM * 2 * (len(s.chunks) + len(s.hi))
    for mode in PLANS:
        table = memory(v, mode)
        assert np.array_equal(table["child"], v["late" if mode == "late" else "child"])
        assert np.array_equal(table["passage"], v["lift" if mode == "local" else "passage"])
        assert t[mode] > 0


def test_lift():
    s = book()
    rng = np.random.default_rng(53)
    v = unit(rng.normal(size=(len(s.lo), DIM)))
    oracle = [
        v[s.parent == j]
        .repeat(np.diff(np.r_[s.left[s.parent == j], s.ptr[j + 1]]), axis=0)
        .sum(axis=0)
        for j in range(len(s.chunks))
    ]
    assert np.allclose(lift(s, v), unit(oracle), atol=2e-4)


def test_blocks():
    s = book()
    events = plan(Engine(), s.chunks, s)
    inputs = list(pack(events, cap=1024, batch=3))
    assert sorted(j for k, _, _ in inputs for j in k) == list(range(len(events)))
    for keep, x, n in inputs:
        assert len(keep) <= 3 and x.size <= 1024
        for r, v, k in zip(x, n, keep, strict=True):
            assert r[:v].tolist() == events[k].tokens and not r[v:].any()


def test_spaces():
    s = Shelf.build([" α  ω  "])
    enc = SimpleNamespace(offsets=[(0, 1), (1, 2), (2, 3), (3, 5), (5, 7)], ids=[7] * 5)
    assert locations(s, 0, enc) == [(0, 0, 5)]
    enc.offsets.reverse()
    with pytest.raises(ValueError):
        locations(s, 0, enc)


def test_protect():
    with pytest.raises(ValueError):
        list(ranges(0, 3))
    with pytest.raises(ValueError):
        list(ranges(5, 2))
    with pytest.raises(ValueError):
        memory({}, "other")
    with pytest.raises(ValueError):
        plan(Engine(), [""])
    with pytest.raises(ValueError):
        merge([], np.zeros((2, 3)), 4)
    with pytest.raises(ValueError):
        list(pack(list(split(0, [5, 6], 1, 2, 512)), cap=1))
