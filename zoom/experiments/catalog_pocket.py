"""Measure real bytes, cold reconstruction and query parity on the portable book archives."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.atlas import Atlas
from src.catalog import Catalog, compile_index, pack
from src.pocket import pack_small
from src.story_compile import Compiler

from .address_data import Estimate
from .address_select import Questions
from .common import write
from .story_data import HOME, ids


def candidates(reader, prompts, stem_all, chapter_ids, correct):
    # Return only numerical outcomes, never the source text or queries.
    ready = time.perf_counter()
    rank = []
    checks = []
    hit = []
    for s, target in zip(prompts, correct, strict=True):
        result = reader.search(s, stem_all)
        rank.append(result[0]["chapter"] if result else -1)
        checks.append(bool(result and result[0]["scale_certified"]))
        hit.append(rank[-1] == chapter_ids[target])
    s = time.perf_counter() - ready
    return np.asarray(rank), np.asarray(checks), np.asarray(hit), s


def run(split):
    records = []
    times = []
    compiler = Compiler(promise=True)
    model = Estimate()
    started = time.perf_counter()
    for bid in ids(split):
        raw = json.loads((HOME / f"{split}-{bid}.source").read_bytes())
        if len(raw["chapters"]) < 2:
            continue
        doc = compiler.encode(raw["text"], raw["chapters"], raw["title"])
        blob = doc.pack()
        doc = Atlas.unpack(blob)
        chapters = [j for j, s in enumerate(doc.sections, 1) if s[-1]]
        t = time.perf_counter()
        state = compile_index(doc, model, True)
        common = time.perf_counter() - t
        prompts = {}
        reference = {}
        for trim in (0, 24):
            q = Questions(split, bid, model, trim)
            prompts[trim] = q.prompts, q.correct, q.weights
        for mode, offline in (("full", False), ("offline", True), ("scales", False)):
            t = time.perf_counter()
            payload = pack(state) if mode == "full" else pack_small(doc, state, offline=offline)
            saved = time.perf_counter() - t
            t = time.perf_counter()
            reader = Catalog.decode(doc, payload)
            loaded = time.perf_counter() - t
            times.append(
                dict(
                    book=bid,
                    mode=mode,
                    n=len(chapters),
                    words=sum(doc.cost),
                    raw=len(doc.text.encode()),
                    archive=len(blob),
                    index=len(payload),
                    terms=len(reader.addr),
                    compile_seconds=common,
                    pack_seconds=saved,
                    load_seconds=loaded,
                )
            )
            for trim, (questions, correct, weights) in prompts.items():
                for stem_all in (False, True):
                    key = (trim, stem_all)
                    ranks, passed, hit, latency = candidates(
                        reader, questions, stem_all, chapters, correct
                    )
                    if mode == "full":
                        reference[key] = ranks
                    moved = ranks != reference[key]
                    assert not (passed & moved).any()
                    records.append(
                        dict(
                            book=bid,
                            mode=mode,
                            trim=trim,
                            stem_all=int(stem_all),
                            prompts=len(hit),
                            hit=weights @ hit,
                            correct=hit.sum(),
                            miss=(ranks < 0).sum(),
                            certified=passed.sum(),
                            violations=(passed & moved).sum(),
                            changes=moved.sum(),
                            lookup=latency,
                        )
                    )
            del reader
        print(bid, len(chapters), round(time.perf_counter() - started, 1), flush=True)
    root = "pocket_" + split
    write(root + "_books", times)
    write(root + "_queries", records)
    summary = []
    for (mode, trim, stem), g in pd.DataFrame(records).groupby(["mode", "trim", "stem_all"]):
        summary.append(
            dict(
                mode=mode,
                trim=trim,
                stem_all=stem,
                books=len(g),
                prompts=g.prompts.sum(),
                success=g.hit.mean(),
                correct=g.correct.sum(),
                changed=g.changes.sum(),
                miss=g.miss.sum(),
                certified=g.certified.sum(),
                violations=g.violations.sum(),
                lookup=g.lookup.sum(),
            )
        )
    write(root, summary)
    sizes = []
    for mode, g in pd.DataFrame(times).groupby("mode"):
        row = dict(
            mode=mode,
            books=len(g),
            n=g.n.sum(),
            words=g.words.sum(),
            raw=g.raw.sum(),
            archive=g.archive.sum(),
            index=g["index"].sum(),
            compile_seconds=g.compile_seconds.sum(),
            pack_seconds=g.pack_seconds.sum(),
            load_seconds=g.load_seconds.sum(),
        )
        sizes.append(row)
        print(row, flush=True)
    write(root + "_storage", sizes)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        run(job)
