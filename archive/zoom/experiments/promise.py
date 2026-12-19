"""Prevent unavoidable chapter overruns, evaluate utility loss and projection exactly."""

import json
import sys
import time

import pandas as pd

from src.atlas import Atlas, digest
from src.story_order import schedule
from src.story_promise import blueprint
from src.story_upper import Utility

from .common import bootstrap, write
from .story_data import ids
from .story_select import FORMULA, LIMITS, Story


def pack(story, tree, ranks):
    e = story.ed
    sections = [[str(i), b, known] for i, (_, b, known) in enumerate(e.ranges)]
    raw = Atlas(
        e.text,
        "",
        digest(e.text.encode()),
        sections,
        e.costs.tolist(),
        ranks.tolist(),
        tree.rate.tolist(),
        "test",
    )
    return Atlas.unpack(raw.pack())


def compare(split, supplied_only=False):
    cfg = json.loads(FORMULA.read_bytes())["order"]["cfg"]
    rows = []
    for bid in ids(split):
        s = Story(split, bid)
        tree = s.field(cfg)
        util = Utility(tree)
        tick = time.perf_counter()
        old = schedule(s.cost, tree.rate, s.ed.section)
        to = time.perf_counter()
        flags = [v[2] for v in s.ed.ranges] if supplied_only else None
        new, stats = blueprint(tree, s.ed.section, guard=flags)
        tn = time.perf_counter()
        x = pack(s, tree, old.ranks())
        y = pack(s, tree, new.ranks())
        for method, d, sec in [
            ("arranged", x, to - tick),
            ("protected", x, to - tick),
            ("planned", y, tn - to),
        ]:
            previous = set()
            for j, (book, chapter) in enumerate(
                zip(LIMITS["book"], LIMITS["chapter"], strict=True)
            ):
                limit = None if method == "arranged" else chapter
                root = d.open(book, protect=limit, supplied_only=supplied_only)
                qs = root["sentences"]
                assert previous <= set(qs)
                previous = set(qs)
                value = util(qs)
                if method == "planned":
                    assert stats[j].words == root["words"] and abs(stats[j].utility - value) < 1e-6
                    assert stats[j].words <= stats[j].maximum <= book
                over = []
                matched = []
                for k, (_, _, is_chapter) in enumerate(d.sections, 1):
                    pane = d.open(chapter, k, book, protect=limit, supplied_only=supplied_only)
                    original = x.open(chapter, k)
                    if limit is not None and (is_chapter or not supplied_only):
                        assert not pane["overrun"]
                        assert original["sentences"] == pane["sentences"]
                    elif not pane["overrun"]:
                        assert original["sentences"] == pane["sentences"]
                    a, b = d.bounds[k]
                    assert {i for i in qs if a <= i < b} <= set(pane["sentences"])
                    over.append(pane["overrun"])
                    if is_chapter:
                        matched.append(pane["overrun"])
                rows.append(
                    dict(
                        method=method,
                        book=bid,
                        slot=j,
                        limit=book,
                        child=chapter,
                        seconds=sec,
                        words=root["words"],
                        score=s.matches(0, qs),
                        utility=float(value),
                        overflows=sum(v > 0 for v in over),
                        extra=sum(over),
                        known_overflows=sum(v > 0 for v in matched),
                        known_extra=sum(matched),
                        known=len(matched),
                        branches=len(over),
                        conditional_max=stats[j].maximum if method == "planned" else None,
                    )
                )
        print(split, bid, round(tn - to, 3), flush=True)
    file = ("promise_supplied_" if supplied_only else "promise_") + split
    write(file + "_books", rows)
    df = pd.DataFrame(rows)
    total = []
    diff = []
    for name, panel in [(-1, df), *list(df.groupby("slot"))]:
        for tag, d in panel.groupby("method"):
            total.append(
                dict(
                    method=tag,
                    slot=name,
                    n=len(d),
                    words=d.words.mean(),
                    score=d.score.mean(),
                    utility=d.utility.mean(),
                    over=d.overflows.sum(),
                    known_over=d.known_overflows.sum(),
                    known=d.known.sum(),
                    extra=d.extra.sum(),
                    max_words=d.conditional_max.mean(),
                    seconds=d.groupby("book").seconds.first().sum(),
                )
            )
            if tag != "planned":
                for metric in ("score", "words", "utility"):
                    v = panel[panel.method == "planned"][metric].to_numpy() - d[metric].to_numpy()
                    delta, lo, hi = bootstrap(v, d.book, 5000)
                    diff.append(
                        dict(baseline=tag, slot=name, metric=metric, delta=delta, lo=lo, hi=hi)
                    )
    write(file, total)
    write(file + "_diff", diff)
    print(pd.DataFrame(total).round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        if split != "--supplied-only":
            compare(split, "--supplied-only" in sys.argv)
