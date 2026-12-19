from dataclasses import replace
from itertools import product
from random import Random

import pytest

from src.fact_compact import Alphabet, Record, key, write
from src.fact_side import Side
from src.fact_side import write as store
from src.fact_symbols import KINDS, Bits, Code, Codec, Reader, assign, fit


def make(seed, k):
    rng = Random(seed)
    n = rng.randrange(1, 18)
    lines = tuple(
        "".join(rng.choices("i🍍-‘ ~.2 Ü好i_😀B\u200d花\u0301'Z", k=rng.randrange(0, 123)))
        for _ in range(n)
    )
    if seed % 10 == 1:
        lines = ("", "")
    elif seed % 10 == 7:
        lines = (" ".join("V" + str(i) for i in range(110)),) * n
    alphabet = Alphabet(lines)
    refs = [alphabet.unrank(rng.randrange(alphabet.base)) for _ in range(max(k // 2, 1))]
    a = tuple(rng.choices([None, *refs], k=k))
    return Record(str(seed), lines, a)


@pytest.mark.parametrize("seed", range(240))
def test_roundtrip(seed):
    k = 1 + (9 * seed) % 51
    doc = make(seed, k)
    for mode in KINDS:
        model = fit([make(seed + 5, k)], k) if mode == "word" else b""
        codec = Codec(mode, k, model)
        code = codec.encode(doc)
        assert codec.decode(replace(doc, addresses=()), code) == doc.addresses
        if mode in ("word", "gamma", "unique"):
            with pytest.raises(ValueError):
                codec.decode(doc, code + b"\x00")


def test_all():
    alpha = Alphabet(("a", "", "b"))
    for n in (1, 2, 3, 4):
        for m in KINDS:
            codec = Codec(m, n, fit([], n) if m == "word" else b"")
            seen = set()
            for v in product([alpha.unrank(q) for q in range(alpha.base)], repeat=n):
                rec = Record("", alpha.lines, v)
                data = codec.encode(rec)
                assert data not in seen
                seen.add(data)
                assert codec.decode(rec, data) == v


def test_decoding():
    with pytest.raises(ValueError):
        Code([2, 2])
    with pytest.raises(ValueError):
        Code([1, 1, 1])
    with pytest.raises(ValueError):
        Code([0, 2, 2])
    with pytest.raises(ValueError):
        Codec("word", 4, b"")
    b = Bits()
    for x in range(1001):
        b.gamma(x)
    reader = Reader(b.blob())
    for x in range(1001):
        assert reader.gamma() == x
    reader.check()
    w = [2, 4, 6, 9, 10, 19]
    c = Code(assign(w))
    for j in range(len(w)):
        b = Bits()
        b.add(*c.enc[j])
        reader = Reader(b.blob())
        assert c.get(reader) == j
        reader.check()


@pytest.mark.parametrize("width", (1, 9, 64))
@pytest.mark.parametrize("mode", KINDS)
def test_side(tmp_path, width, mode):
    docs = [make(j, 72) for j in range(25)]
    codec = Codec(mode, 72, fit(docs, 72) if mode == "word" else b"")
    pairs = sorted((key(x.title, x.lines), x) for x in docs)
    rows = [(h, x.title, x.lines, [0] * 72) for h, x in pairs]
    text, side = tmp_path / "t", tmp_path / "s"
    roles = tuple(str(i) for i in range(72))
    write(text, rows, roles, "text", 2, "test")
    output = store(side, text, [codec.encode(x) for h, x in pairs], codec, width)
    assert side.stat().st_size == output["total"]
    with Side(side, text) as b:
        for i in range(len(docs) - 1, -1, -1):
            h, doc = pairs[i]
            assert b.locate(h) == b.at(i) == doc
        with pytest.raises(KeyError):
            b.locate("0" * 64)
        with pytest.raises(IndexError):
            b.at(-1)
    write(text, rows, roles, "text", 4, "test")
    with pytest.raises(ValueError):
        Side(side, text)
    write(text, rows, roles, "text", 2, "test")
    data = side.read_bytes()
    for bad in [
        data[:-1],
        data[:3],
        data[:23] + bytes([data[23] ^ 1]) + data[24:],
        data[:-1] + bytes([data[-1] ^ 1]),
    ]:
        side.write_bytes(bad)
        with pytest.raises(ValueError), Side(side, text) as b:
            b.at(len(pairs) - 1)
