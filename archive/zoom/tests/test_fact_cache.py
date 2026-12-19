from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.fact_cache import Library, codes, decode
from src.fact_codec import RELATIONS, encode
from src.fact_read import Location, Request
from src.fact_spans import decision, evaluate
from src.two_roles import source_key


@pytest.mark.parametrize("seed", range(229))
def test_best_slot(seed):
    rng = np.random.default_rng(seed)
    n = 3
    k = 1 + seed % 9
    t = 2 + seed % 42
    width = (1, 3, 7, 30, 512)[seed % 5]
    raw = rng.normal(size=(n, t, k, 2)).astype("f")
    if seed % 3 == 0:
        raw = np.round(raw)
    if seed % 13 == 0:
        raw.fill(0.0)
    h = (seed % 5) + 2
    pieces = np.arange(t) // h
    rows = np.tile(pieces, (n, 1))
    rows[0, :2] = -1
    rows[-1, :] = -1
    a = np.tile(np.arange(t) % h * 2, (n, 1))
    b = a + 2
    all_slots = codes(raw, [rows, a, b], np.empty((n, 0), "i"), width)
    ids = rng.integers(k, size=(n, k))
    some = codes(raw, [rows, a, b], ids, width)
    assert np.array_equal(np.take_along_axis(all_slots, ids, axis=1), some)
    lines = ("xx" * h,) * (pieces.max() + 1)
    for r in range(n):
        for j in range(k):
            s = evaluate(raw[r, :, j], rows[r], len(lines), width, 1.0, True)
            key = decision(s, "peak")
            expected = None
            if key is not None:
                line, x, y = key
                x, y = a[r, x], b[r, y]
                expected = (line, x, y, lines[line][x:y])
            assert decode(all_slots[r, j], lines) == expected


def test_reject_bad_inputs():
    raw = np.ones((1, 3, 2, 2), "f")
    roles = np.empty((1, 0), "i")
    left = np.array([[0, 1, 2]])
    for bad in ([2, 1, 1], [2, -1, 2], [-2, 0, 1], [0, 1, 65535]):
        with pytest.raises(ValueError):
            codes(raw, [np.array([bad]), left, left + 1], roles)
    for bad in (np.array([[11]]), np.array([[-1]]), np.empty((2, 0))):
        with pytest.raises(ValueError):
            codes(raw, [left, left, left + 1], bad)
    raw[0, 0, 0, 0] = np.inf
    with pytest.raises(ValueError):
        codes(raw, [left, left, left + 1], roles)
    with pytest.raises(ValueError):
        decode(2, ("unavailable",))


class Letters:
    def encode_batch(self, texts, add_special_tokens):
        assert not add_special_tokens
        return [
            SimpleNamespace(ids=[ord(v) for v in x], offsets=[(i, i + 1) for i in range(len(x))])
            for x in texts
        ]


def author(ids, flags):
    out = np.arange(len(RELATIONS), dtype="f")
    m = ids[..., None].astype("f")
    return np.stack((m * out % 13, -m + out), -1)


def req(t, r, lines):
    return Request(t, tuple(lines), r, source_key(t, lines), False, (), 2, 0, 0)


@pytest.mark.parametrize("seed", range(39))
def test_retention_and_invalidation(seed):
    terms = ["Blue", "", "a bb", "ἄνδρα", "hello, world", "Y " * 300]
    requests = [
        req("A" + str(i), RELATIONS[i % len(RELATIONS)], terms[: 1 + (seed + i) % len(terms)])
        for i in range(13)
    ]
    t = requests[0]
    change = req(t.name, t.role, (*t.lines, "new"))
    inputs = [*requests, requests[0], change, replace(t, role=RELATIONS[3])]
    truth = []
    for a in inputs:
        c = encode(a.name, a.lines, tok=Letters())
        channel = RELATIONS.index(a.role)
        y = author(c.ids[None], c.shape[None])[0, :, channel]
        out = Location(a, c, evaluate(y, c.line, len(a.lines))).top("peak")
        truth.append(out)
    for policy in ("fresh", "pair", "source", "raw", "batch"):
        library = Library(
            author, policy, capacity=32 + seed * 3, maximum=1 + (seed % 7), tokenizer=Letters()
        )
        for _ in range(2):
            if policy in ("raw", "batch"):
                library.write(inputs)
                predicted = [Location.fetch(library, p).top("peak") for p in inputs]
            else:
                predicted = library.quote(inputs)
            assert predicted == truth
        assert (
            library.work.writes
            == {"fresh": 32, "pair": 15, "source": 14, "raw": 14, "batch": 28}[policy]
        )
        assert library.work.writes + library.work.skipped == 32
        if policy in ("raw", "batch"):
            with pytest.raises(ValueError):
                library.quote(inputs)
        else:
            assert library.work.encoded == library.work.fields * 8
            with pytest.raises(ValueError):
                library.get(t.h, t.role)
