from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from src.accounts import Account
from src.record import NAMES, Record, digest
from src.writer import assemble, increments, release, tiers


def fixture():
    x = "  Äda didn't agree.\r\nNeither did Joe.\n \t"
    return Record(
        x,
        "Edition B",
        [2, 1, 1, 3, 3, 4],
        [1, 2, 3, 4],
        [3, 6],
        [1, 3],
        {"edition": digest(x.encode())},
    )


def test_unicode_space_and_binary_tamper():
    original = fixture()
    b = original.pack()
    opened = Record.unpack(b)
    assert opened.verify(original.source)["blocks"] == 4
    assert opened.open(words=0)["next"] == 2
    assert opened.open(words=1)["parts"] == []
    assert opened.open(words=2)["parts"][0]["text"] == "didn't agree."
    assert opened.open(level="sentences")["shown"] == 5
    assert opened.open(words=600)["parts"] == [
        dict(start=0, end=len(original.source), text=original.source)
    ]
    for bad in [b"unknown", b[:-1], b + b"others", b[:31] + bytes([b[31] ^ 8]) + b[32:]]:
        with pytest.raises(ValueError):
            Record.unpack(bad)
    with pytest.raises(ValueError):
        opened.verify(original.source.replace("\r\n", "\n"))
    with pytest.raises(ValueError):
        replace(original, marked=[0])
    with pytest.raises(ValueError):
        replace(original, breaks=[4, 3, 2, 4])
    with pytest.raises(ValueError):
        replace(original, ranks=[3, 1, 1, 3, 3, 4])
    for opts in [
        {"level": "abc"},
        {"words": -1},
        {"words": 1.5},
        {"words": 1, "level": "detail"},
        {},
    ]:
        with pytest.raises(ValueError):
            opened.open(**opts)


def test_ties_small_documents_and_qualifiers():
    keys, cuts, ends = release([2, 3], ([0, 3], [0, 3]), [(np.ones(5), np.zeros(4))] * 2)
    assert keys == [1, 2, 2, 1, 2]
    assert cuts == [1, 1, 2, 2] and ends == [2, 5]
    with pytest.raises(ValueError):
        tiers([2], [0], [1])
    rng = np.random.default_rng(873)
    for x in [
        "short",
        "One trial.",
        "Nothing was agreed. Nothing.",
        "The library may open earlier.\r\nIt could not stay open. Unless approved, no.",
        "The group didn't disagree.\n" + "but if and only if. " * 34,
    ]:
        doc = Account.parse(x)
        record = assemble(doc, rng.uniform(size=(sum(doc.words), 2, 4)), "Temporary", True)
        f = Record.unpack(record.pack())
        f.verify(x)
        indices = set()
        for limit in range(len(f.ranks) + 2):
            a = f.open(words=limit)
            assert a["shown"] <= limit and (a["next"] is None or a["next"] > limit)
            ids = {
                i
                for i, (left, right) in enumerate(f.spans)
                if any(p["start"] <= left and p["end"] >= right for p in a["parts"])
            }
            assert indices <= ids
            assert len(ids) == a["shown"]
            begin = 0
            for end in f.ends:
                if set(range(begin, end)) & ids:
                    assert all(i in ids for i in f.marked if begin <= i < end)
                begin = end
            indices = ids
        for label, ct in zip(NAMES, f.counts, strict=True):
            assert f.open(level=label)["shown"] == ct


def test_conditional_prices_optimal_exhaustive():
    rng = np.random.default_rng(2701)
    for _ in range(80):
        lengths = rng.integers(1, 5, size=rng.integers(1, 6))
        n = lengths.sum()
        start = rng.integers(0, 3, n)
        a, b = np.flatnonzero(start == 0), np.flatnonzero(start <= 1)
        level, sid, _ = tiers(lengths, a, b)
        u, g = rng.normal(size=n), rng.uniform(0, 2, n - 1)
        for tier in range(4):
            groups = increments(level, sid, tier, u, g)
            if not groups:
                continue
            assert sorted(i for _, group in groups for i in group) == list(
                np.flatnonzero(level == tier)
            )
            choices = []
            for flags in product([0, 1], repeat=len(groups)):
                mask = level < tier
                for bit, (_, ids) in zip(flags, groups, strict=True):
                    mask[ids] = bit
                val = u[mask].sum() + g[mask[:-1] & mask[1:]].sum()
                choices.append((flags, val, mask.sum()))
            for price in [*rng.normal(size=3), *(p for p, _ in groups)]:
                best = max(v - price * k for _, v, k in choices)
                for strict in [True, False]:
                    pick = tuple(p > price if strict else p >= price for p, _ in groups)
                    v = next(v - price * k for f, v, k in choices if f == pick)
                    assert abs(v - best) < 1e-8
