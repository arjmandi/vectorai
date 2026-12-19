"""Compile level-independent word proposals. Build labels exclusively on training articles."""

import sys
import time

import numpy as np

from src.data import CACHE
from src.discourse import Discourse, geometry
from src.manuscript import propose, scan, targets
from src.outlines import Outline

from .article_fit import chunks, from_cache
from .common import write
from .ladder_data import NEW, ROOT, TRAIN, VALID


def name(part, lo):
    return ROOT / f"source-{part}-{lo}.npz"


class Shortlist:
    def __init__(self):
        self.writer = Outline(False)
        self.model = Discourse(("local",))

    def inputs(self, sentences, title, embedding):
        _, f, _ = self.writer.compile(sentences, title)
        geo = geometry(f, embedding)
        scores = self.model.predict(geo, "local")
        chosen = propose(scores, f)
        return scan(sentences, title, chosen, scores, f, geo)


def block(engine, part, lo, rows, path):
    start = time.perf_counter()
    labels = part in TRAIN
    data = []
    prep = 0.0
    marking = 0.0
    for r, embedding in from_cache(rows, path):
        t = time.perf_counter()
        x, g = engine.inputs(r["sentences"], r["title"], embedding)
        prep += time.perf_counter() - t
        if labels:
            t = time.perf_counter()
            x["label"] = targets(g, r["targets"], x["length"])
            marking += time.perf_counter() - t
        data.append(x)
    w = np.r_[0, np.cumsum([len(x["word"]) for x in data])]
    k = np.r_[0, np.cumsum([len(x["choice"]) for x in data])]
    out = {field: np.concatenate([x[field] for x in data]) for field in data[0]}
    assert np.array_equal(np.r_[0, out["length"].cumsum()][k], w)
    dest = name(part, lo)
    temp = dest.with_suffix(".temporary.npz")
    np.savez(temp, ids=np.array([r["id"] for r in rows]), ptr=w, sent=k, **out)
    temp.replace(dest)
    return dict(
        part=part,
        start=lo,
        n=len(rows),
        available=sum(len(r["sentences"]) for r in rows),
        selected=k[-1],
        words=w[-1],
        lexical=out["word"].shape[1],
        context=out["sentence"].shape[1],
        labels=labels,
        build=prep,
        credits=marking,
        total=time.perf_counter() - start,
        bytes=dest.stat().st_size,
    )


def run(phase):
    assert CACHE.is_dir()
    ROOT.mkdir(exist_ok=True)
    sections = {"fit": TRAIN + VALID, "audit": NEW, "pilot": TRAIN[:1]}[phase]
    engine = Shortlist()
    log = []
    t = time.perf_counter()
    for part, lo, rows, path in chunks(sections):
        if phase == "pilot":
            rows_out = block(engine, part, lo, rows, path)
            print(rows_out, flush=True)
            return
        stats = block(engine, part, lo, rows, path)
        log.append(stats)
        if lo % 96 == 0 or len(rows) < 12:
            print(
                part, lo, len(rows), stats["words"], round(time.perf_counter() - t, 1), flush=True
            )
            write("ladder_inputs_" + phase, log)
    write("ladder_inputs_" + phase, log)


if __name__ == "__main__":
    run(sys.argv[1])
