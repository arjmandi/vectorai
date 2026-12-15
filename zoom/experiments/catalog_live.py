"""Verify the writer, standalone reader, support addresses and zoom on the book panel."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.atlas import Atlas
from src.catalog import Catalog, compile_index, pack, unpack
from src.story_compile import Compiler
from src.surprise import Batch, Chosen

from .address_data import Estimate
from .address_select import Questions, ranking
from .common import write
from .recognition import laws
from .story_data import HOME, ids

LEVELS = (1, 8, 21, 32, 39, 48, 64, 96, 144, 256, 512, 1024)


def check(plan, precise):
    n = 0
    prev = None
    for b in (*LEVELS, plan.total):
        view = plan.open(b, precise)
        assert len(view["text"].split()) == view["words"]
        assert view["words"] <= b and view["credit"] <= view["upper"] + 1.0e-9
        if precise:
            assert view["words"] == min(b, plan.total)
        if view["words"]:
            a, t = view["start"], view["end"]
            assert plan.book.text[a:t] == view["text"]
            if prev:
                assert a <= prev[0] and t >= prev[1]
            prev = (a, t)
        n += 1
    assert prev == (
        plan.book.spans[plan.base][0],
        plan.book.spans[plan.base + len(plan.prefix) - 2][1],
    )
    return n


def time_level(reader, prompts, stem_all, chapter_ids, correct):
    cols = [j - 1 for j in chapter_ids]
    t0 = time.perf_counter()
    a = np.stack([reader.scores(reader.keys(s, stem_all)) for s in prompts])[:, cols]
    search = time.perf_counter() - t0
    elapsed = serve = 0.0
    views = miss = 0
    success = []
    times = []
    for s, target in zip(prompts, correct, strict=True):
        t = time.perf_counter()
        if not reader.search(s, stem_all):
            miss += 1
            success.append(0)
            continue
        plan = reader.plan(s, stem_all=stem_all)
        now = time.perf_counter()
        elapsed += now - t
        success.append(int(plan.chapter == chapter_ids[target]))
        for b in LEVELS:
            plan.open(b)
        end = time.perf_counter()
        times.append(end - t)
        serve += end - now
        views += check(plan, True) + check(plan, False)
    return (
        a,
        np.array(success),
        dict(
            unmatched=miss,
            search=search,
            plan=elapsed,
            open=serve,
            median_ms=np.median(times) * 1e3,
            p95_ms=np.quantile(times, 0.95) * 1e3,
            checks=views,
        ),
    )


def run(split):
    records = []
    times = []
    compiler = Compiler(promise=True)
    model = Estimate()
    policy = laws()["all"]
    start = time.perf_counter()
    for bid in ids(split):
        raw = json.loads((HOME / f"{split}-{bid}.source").read_bytes())
        if len(raw["chapters"]) < 2:
            continue
        t = time.perf_counter()
        doc = compiler.encode(raw["text"], raw["chapters"], raw["title"])
        blob = doc.pack()
        archive = time.perf_counter() - t
        doc = Atlas.unpack(blob)
        chapters = [j for j, s in enumerate(doc.sections, 1) if s[-1]]
        t = time.perf_counter()
        index = pack(compile_index(doc, model, True))
        writer = time.perf_counter() - t
        t = time.perf_counter()
        parsed = Catalog(doc, unpack(index))
        load = time.perf_counter() - t
        times.append(
            dict(
                book=bid,
                n=len(chapters),
                words=sum(doc.cost),
                raw=len(doc.text.encode()),
                archive=len(blob),
                index=len(index),
                terms=len(parsed.addr),
                source_seconds=archive,
                writer_seconds=writer,
                load_seconds=load,
            )
        )
        for trim in (0, 24):
            q = Questions(split, bid, model, trim)
            assert q.n == len(chapters)
            expected = Batch(Chosen(q.d, q.pred), q.q).solve(policy)[-1]
            for mode in ("lexicon", "snowball"):
                a, hit, stats = time_level(
                    parsed, q.prompts, mode == "snowball", chapters, q.correct
                )
                score, rr = ranking(a, q.correct)
                error = np.max(abs(expected - a))
                if mode == "snowball":
                    assert error < 1.0e-7, error
                records.append(
                    dict(
                        book=bid,
                        mode=mode,
                        trim=trim,
                        prompts=len(hit),
                        hit=q.weights @ hit,
                        top=q.weights @ score,
                        rr=q.weights @ rr,
                        correct=hit.sum(),
                        max_difference=error,
                        changes=(a.argmax(1) != expected.argmax(1)).sum(),
                        **stats,
                    )
                )
        print(bid, len(chapters), round(time.perf_counter() - start, 1), flush=True)
    root = "catalog_" + split
    write(root + "_books", times)
    write(root + "_queries", records)
    summary = []
    for (mode, trim), g in pd.DataFrame(records).groupby(["mode", "trim"]):
        summary.append(
            dict(
                mode=mode,
                trim=trim,
                books=len(g),
                prompts=g.prompts.sum(),
                success=g.hit.mean(),
                top=g.top.mean(),
                rr=g.rr.mean(),
                correct=g.correct.sum(),
                max_difference=g.max_difference.max(),
                changes=g.changes.sum(),
                search=g.search.sum(),
                plan=g.plan.sum(),
                open=g.open.sum(),
                unmatched=g.unmatched.sum(),
                checks=g.checks.sum(),
            )
        )
        print(summary[-1], flush=True)
    write(root, summary)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        run(job)
