from dataclasses import replace
from itertools import product
from pathlib import Path
from random import Random

import pytest

from src.atlas import Atlas, digest
from src.catalog import Catalog, compile_index, pack, unpack
from src.region import Interval

ROOT = Path(__file__).resolve().parents[1] / "output"


def sample(counts):
    text = "\n\t".join(" ".join([f"Étude{i}_{j}!" for j in range(c)]) for i, c in enumerate(counts))
    return Atlas(
        text,
        "Lesson",
        digest(text.encode()),
        [["All", len(counts), True]],
        counts,
        list(range(len(counts))),
        [1.0] * len(counts),
        "reader",
    )


@pytest.mark.parametrize("seed", range(140))
def test_every_anchored_interval(seed):
    rng = Random(seed + 194)
    n = rng.randrange(1, 14)
    anchor = rng.randrange(n)
    cost = [rng.randrange(1, 8) for _ in range(n)]
    gain = [rng.randrange(0, 21) / 2 for _ in range(n)]
    doc = sample(cost)
    pos = rng.randrange(cost[anchor])
    target = doc.text.split()[sum(cost[:anchor]) + pos]
    rule = Interval(doc, 1, anchor, pos, gain)
    prices = rule.prices
    assert all(x >= y for x, y in zip(prices, prices[1:], strict=False))
    choices = [
        (sum(cost[a:b]), sum(gain[a:b]))
        for a, b in product(range(anchor + 1), range(anchor + 1, n + 1))
    ]
    for b, p in zip(rule.steps, prices, strict=True):
        assert b.value - p * b.cost == pytest.approx(max(g - p * c for c, g in choices))
    ahead = ["", ""]
    for budget in range(sum(cost) + 2):
        cap = max([0.0, *[g for c, g in choices if c <= budget]])
        for i, precise in enumerate([False, True]):
            v = rule.open(budget, precise)
            assert v["words"] == len(v["text"].split()) <= budget
            assert v["credit"] <= cap + 1.0e-10 <= v["upper"] + 1.0e-8
            if v["words"]:
                assert target in v["text"] and doc.text[v["start"] : v["end"]] == v["text"]
                inside = [
                    z for z, (a, b) in enumerate(doc.spans) if v["start"] <= a and v["end"] >= b
                ]
                assert v["credit"] == pytest.approx(sum(gain[j] for j in inside))
            if precise:
                assert v["words"] == min(sum(cost), budget)
            assert ahead[i] in v["text"]
            ahead[i] = v["text"]
    with pytest.raises(ValueError):
        rule.open(-1)
    assert rule.open(sum(cost))["text"] == doc.text


def test_alice_reader():
    r = Catalog.load(ROOT / "alice-planned.vza", ROOT / "alice.vix")
    assert r.search("wine tea")[0]["chapter"] == 7
    f = r.plan("wine tea")
    assert f.open(21)["text"] in f.open(39)["text"]
    assert f.open(39)["text"].startswith("“Have some wine,”")
    assert f.open(39)["text"].endswith("said the March Hare.")
    assert r.search(" zzzunknown 3137379999 ") == []
    with pytest.raises(ValueError):
        r.plan("the and of")
    with pytest.raises(ValueError):
        r.plan("tea wine", chapter=143)
    with pytest.raises(ValueError):
        r.plan(None)


def test_integrity():
    book = sample([2, 4, 3])
    raw = compile_index(book)
    payload = pack(raw)
    assert Catalog(book, unpack(payload)).search("tude0")
    for s in (
        payload[:20],
        b"bad",
        payload + b" ",
        payload[:-2],
        payload[:15] + b"A" + payload[16:],
    ):
        with pytest.raises(ValueError):
            unpack(s)
    with pytest.raises(ValueError):
        Catalog(replace(book, recipe="new"), raw)
    for k, v in (
        ("scale", []),
        ("scale", [-1]),
        ("scale", [float("inf")]),
        ("scale", [0]),
        ("words", None),
        ("words", [["a", False, ["a"], [[-1, 1]]]]),
        ("words", [["a", False, ["a"], [[2, 1], [1, 1]]]]),
    ):
        with pytest.raises(ValueError):
            Catalog(book, {**raw, k: v})


def test_unmarked_sections():
    book = sample([1, 1, 1])
    book = replace(book, sections=[["intro", 1, False], ["narrative", 3, True]])
    state = compile_index(book, supplied_only=True)
    reader = Catalog(book, state)
    assert reader.search("tude0") == []
    assert reader.search("tude1")[0]["chapter"] == 2
    assert reader.plan("tude1").open(10)["words"] == 2
