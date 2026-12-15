"""Verify the download-free writer, query scope, and chapter-preserving excerpts."""

import json
import sys
import zlib
from contextlib import nullcontext
from functools import partial
from time import perf_counter as clock
from unittest.mock import patch

import numpy as np
from rapidfuzz.distance import LCSseq

from reports.books import WORKS, source
from src import source_book
from src.atlas import Atlas
from src.catalog import Catalog, compile_index
from src.pocket import pack_small
from src.story_compile import Compiler

from .address_data import MODEL, Estimate
from .common import write
from .story_data import HOME, ids, targets
from .story_select import LIMITS, tokenize

ARMS = ("source", "initial", "learned")


def score(text, refs):
    out = tokenize(text)
    return sum(2 * LCSseq.similarity(out, ref) / max(1, len(out) + len(ref)) for ref in refs) / len(
        refs
    )


def build(raw, arm, check=True):
    if arm not in ARMS:
        raise ValueError("Check writer")
    started = clock()
    model = Compiler("order" if arm == "learned" else "source", promise=True, supplied_only=True)
    env = (
        patch.object(source_book, "rates", partial(source_book.rates, propagate=False))
        if arm == "initial"
        else nullcontext()
    )
    audit = {}
    with env:
        book = model.encode(raw["text"], raw["chapters"], raw["title"], audit)
    blob = book.pack()
    encoded = clock()
    other = Atlas.unpack(blob)
    if other.text != raw["text"] or other.edition != book.edition:
        raise ArithmeticError("Inexact book")
    shared = model.bytes
    n = len(raw["chapters"])
    if check and (len(other.cost) != len(audit["forecast"]) or audit["last_bound"] > 1e-6):
        raise ArithmeticError("Inexact rates")
    t0 = clock()
    reader = None
    size = 0
    if n:
        learned = Estimate() if arm == "learned" else None
        if learned:
            shared += MODEL.stat().st_size + MODEL.with_suffix(".npy").stat().st_size
        state = compile_index(other, learned, True)
        obj = pack_small(other, state, offline=True)
        size = len(obj)
        reader = Catalog.decode(other, obj)
    saved = clock()
    text = raw["text"].encode()
    return (
        other,
        reader,
        dict(
            arm=arm,
            supplied=n,
            words=sum(book.cost),
            sentences=len(book.cost),
            source=len(text),
            zlib=len(zlib.compress(text, 9)),
            archive=len(blob),
            extra=size,
            predictors=shared,
            iterations=audit.get("iterations", -1),
            residual=audit["last_bound"],
            encode=encoded - started,
            decode=t0 - encoded,
            index=saved - t0,
        ),
    )


def public():
    stats = []
    queries = []
    for key, (title, _, prompts) in WORKS.items():
        text, chapters = source(key)
        book, reader, row = build(dict(text=text, chapters=chapters, title=title), "source")
        for i, query in enumerate(prompts):
            plan = reader.plan(query)
            prev = None
            for limit in (1, 21, 39, 119):
                excerpt = plan.open(limit)
                a, b = excerpt["start"], excerpt["end"]
                if text[a:b] != excerpt["text"] or len(text[a:b].split()) != min(plan.total, limit):
                    raise ArithmeticError("Quote differs from edition")
                if prev and not a <= prev[0] <= prev[1] <= b:
                    raise ArithmeticError("Quote changed locations")
                prev = a, b
                queries.append(
                    dict(
                        book=key,
                        prompt=i,
                        cap=limit,
                        chapter=excerpt["chapter"],
                        start=a,
                        end=b,
                        words=excerpt["words"],
                        complete=int(excerpt["anchor_visible"]),
                    )
                )
        stats.append(dict(book=key, **row))
        print(key, len(prompts), len(book.cost), row["iterations"], row["residual"], flush=True)
    write("portable_public", stats)
    write("portable_public_views", queries)


def chapters(book):
    return [j for j, s in enumerate(book.sections, 1) if s[-1]]


def test_views(book, refs):
    outer = []
    result = []
    queries = [refs["book"], *refs["chapters"]]
    for ch, gold in zip([0, *chapters(book)], queries, strict=True):
        axis = "chapter" if ch else "book"
        label = list(map(tokenize, gold))
        shown = set()
        for i, cap in enumerate(LIMITS[axis]):
            parent = LIMITS["book"][i] if ch else None
            panel = book.open(cap, ch, parent, protect=LIMITS["chapter"][i], supplied_only=True)
            unrestricted = book.open(cap, ch)
            out = " ".join(x["text"] for x in panel["excerpts"])
            used = set(panel["sentences"])
            if not shown <= used or not len(out.split()) == panel["words"] <= cap:
                raise ArithmeticError("Subscription lost, or over budget")
            if ch:
                a, b = book.bounds[ch]
                if not {j for j in outer[i] if a <= j < b} <= used:
                    raise ArithmeticError("Parent view lost")
            else:
                outer.append(used)
            if any(book.text[x["start"] : x["end"]] != x["text"] for x in panel["excerpts"]):
                raise ArithmeticError("Quote disconnected")
            shown = used
            result.append(
                dict(
                    axis=axis,
                    branch=ch,
                    level=i,
                    cap=cap,
                    words=panel["words"],
                    runs=len(panel["excerpts"]),
                    blank=int(not used),
                    score=score(out, label),
                    no_protection=unrestricted["words"],
                    clipped=unrestricted["words"] - panel["words"],
                )
            )
    return result


def lookup(reader, gold, cut):
    results = []
    winners = []
    for target, group in zip(chapters(reader.book), gold, strict=True):
        success = miss = 0
        for query in group:
            request = " ".join(query.split()[:cut]) if cut else query
            found = reader.search(request)
            chosen = found[0]["chapter"] if found else -1
            success += int(chosen == target)
            miss += not found
            winners.append(chosen)
        results.append(
            dict(
                axis="lookup",
                branch=target,
                level=cut,
                cap=cut,
                n=len(group),
                correct=success,
                blank=miss,
                score=success / len(group),
            )
        )
    return results, winners


def summaries(rows):
    results = []
    for axis, levels in [("book", (0, 1, 2, -1)), ("chapter", (0, 1, 2, -1)), ("lookup", (0, 24))]:
        for level in levels:
            select = [v for v in rows if v["axis"] == axis and (level < 0 or v["level"] == level)]
            books = sorted({v["book"] for v in select})
            if not books:
                continue
            r = np.random.default_rng(9452)
            draw = r.integers(len(books), size=(10000, len(books)))
            for arm in ARMS:
                claims = [v for v in select if v["arm"] == arm]
                vals = np.array(
                    [np.mean([v["score"] for v in claims if v["book"] == k]) for k in books]
                )
                if arm == "source":
                    baseline = vals
                change = baseline - vals
                low, high = np.quantile(change[draw].mean(axis=1), [0.025, 0.975])
                results.append(
                    dict(
                        axis=axis,
                        level=level,
                        arm=arm,
                        books=len(books),
                        slots=len(claims),
                        n=sum(v.get("n", 1) for v in claims),
                        correct=sum(v.get("correct", 0) for v in claims),
                        blank=sum(v["blank"] for v in claims),
                        score=vals.mean(),
                        source_gain=change.mean(),
                        low=low,
                        high=high,
                        words=np.mean([v.get("words", 0) for v in claims]),
                        runs=np.mean([v.get("runs", 0) for v in claims]),
                    )
                )
    return results


def assess(split):
    if split not in ("val", "test"):
        raise ValueError("Unknown panel")
    views, hits, storage = [], [], []
    for bid in ids(split):
        raw = json.loads((HOME / f"{split}-{bid}.source").read_bytes())
        dest = {}
        for arm in ARMS:
            book, reader, row = build(raw, arm, arm != "learned")
            storage.append(dict(book=bid, **row))
            refs = targets(split, bid)
            for view in test_views(book, refs):
                views.append(dict(book=bid, arm=arm, **view))
            if len(raw["chapters"]) >= 2:
                for cut in (0, 24):
                    decisions, win = lookup(reader, refs["chapters"], cut)
                    if arm == "source":
                        dest[cut] = win
                    elif arm == "initial" and dest[cut] != win:
                        raise ArithmeticError("Changing sentence rates affected the chapter")
                    for hit in decisions:
                        hits.append(dict(book=bid, arm=arm, **hit))
            print(split, bid, arm, row["words"], row["archive"], len(views), len(hits), flush=True)
            del book, reader
    summary = summaries([*views, *hits])
    for name, rows in (
        ("storage", storage),
        ("views", views),
        ("lookup", hits),
        ("score", summary),
    ):
        write(f"portable_{split}_{name}", rows)
    for row in summary:
        if row["axis"] == "lookup" or row["level"] == -1:
            print(row, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["public"]:
        public()
    else:
        assess(sys.argv[1])
