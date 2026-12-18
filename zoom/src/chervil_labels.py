"""Links to human labels only after answer choices have been frozen."""

import numpy as np

from .caraway import TEST, TRAIN, normalized, path, read, records
from .caraway_features import pages
from .caraway_labels import Truth, in_view, literal, visible_gold
from .caraway_rank import LIMIT
from .caraway_reader import BOUNDARY, captured
from .chervil import COST, original_spans
from .chervil_field import addresses
from .guten import check


def tags(which):
    check(which in ("val", "eval"))
    split = TEST if which == "eval" else TRAIN
    for r in records("source"):
        if r["split"] != split:
            continue
        gold = read(path(r["shard"], "gold"), r["gold"])
        for j, ((s, k, seen), g) in enumerate(zip(pages(r), gold, strict=True)):
            if which == k:
                yield r["shard"], j, normalized(s["title"]), seen, Truth.make(s, g, which)


def opportunities(t, e, v):
    """Separate what is visible, representable as one span, and in the scored list."""
    text = visible_gold(t, e.ids)[0]
    long = set(tuple(pair[:2]) for pair in e.cs[e.src[:, 0]])
    choices = [original_spans(e.ids, u) for u in e.unit]
    check(all(u == literal(e.ids, k) for k, u in zip(e.unit, choices, strict=True)))
    pos = e.j % BOUNDARY * LIMIT
    possible = False
    for j, (_, _, _, a, b) in enumerate(e.src):
        u, w = v["ptr"][pos + j : pos + j + 2]
        check((a, b) == tuple(v["data"][pos + j, :2]) and b - a == w - u)
        for k, unit in text.items():
            if len(k) != 1 or not unit or literal(e.ids, unit) != k:
                continue
            i, h = unit[0]
            if (
                a <= i < h <= b
                and v["sizes"][u + i - a]
                and v["sizes"][u + h - 1 - a]
                and v["sizes"][u + i - a : u + h - a].sum() <= COST
            ):
                possible = True
    good = np.array([k in t.short for k in choices], bool)
    top = np.unique(e.father, return_index=True)[1]
    result = dict(
        n=1,
        long=bool(t.long),
        short=bool(t.short),
        text=bool(t.text),
        multi=bool(t.text) and all(len(u) > 1 for u in t.text),
        verdict=any(isinstance(u, int) for u in t.short),
        long_available=any(k in long for k in t.long),
        parent=any(in_view([(a, b)], text.values()) for _, a, b, _, _ in e.src if b > a),
        crop=any(in_view([(a, b)], text.values()) for _, _, _, a, b in e.src if b > a),
        endpoint=possible,
        top=good[top].any(),
        six=(good & e.primary).any(),
        any_set=good.any(),
        multi_set=(good & ~e.primary).any(),
    )
    check(
        result["text"]
        >= result["parent"]
        >= result["crop"]
        >= result["endpoint"]
        >= result["six"]
        >= result["top"]
    )
    check(result["crop"] >= result["any_set"] >= result["six"])
    return {k: int(v) for k, v in result.items()}


def graded(which, requests, plans):
    split = TEST if which == "eval" else TRAIN
    captures = {(r["shard"], int(r["block"])): r for r in records("read_" + split)}
    check(len(plans) > 0)
    prev = None
    for e, (shard, j, title, seen, t), idx in zip(requests, tags(which), plans, strict=True):
        check((e.shard, e.j, normalized(e.title)) == (shard, j, title))
        block = (shard, j // BOUNDARY)
        if block != prev:
            reader = captured(captures[block])
            prev = block
        choices = addresses(e, idx)
        good = [(a in t.long, b in t.short) for a, b in choices]
        mismatch = [
            bool(a is not None and isinstance(b, tuple) and any(x < a[0] or y > a[1] for x, y in b))
            for a, b in choices
        ]
        supply = opportunities(t, e, reader)
        yield title, seen, (bool(t.long), bool(t.short)), good, mismatch, supply
