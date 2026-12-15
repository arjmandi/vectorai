"""Measure the overhead of retaining every saved answer on top of one indexed source file."""

import hashlib
import random
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import orjson

from src.fact_compact import Book
from src.fact_compact import write as plain
from src.fact_side import Side
from src.fact_side import write as store
from src.fact_symbols import KINDS, Codec, fit

from .common import write
from .fact_data import WORK


def evaluate(file, text, rows, estimates, identities, name):
    rng = random.Random(2771587)
    n = len(rows)
    k = len(rows[0].addresses)
    picks = [(identities[rng.randrange(n)], rng.randrange(k)) for _ in range(10000)]
    schedule = list(estimates)
    logs = []
    for run in range(3):
        rng.shuffle(schedule)
        for i, method in enumerate(schedule):
            start = perf_counter()
            answers = []
            with Book(text) if method == "text" else Side(file[method], text) as reader:
                opened = perf_counter()
                for h, j in picks:
                    item = reader.locate(h)
                    answers.append(orjson.dumps(item.title if method == "text" else item.quote(j)))
                stop = perf_counter()
                blocks = reader.pages if method == "text" else reader.book.pages
                index = 0 if method == "text" else reader.opened
            sig = hashlib.sha256(b"\n".join(answers)).hexdigest()
            logs.append(
                dict(
                    name=name,
                    method=method,
                    run=run,
                    order=i,
                    n=len(picks),
                    opened_s=opened - start,
                    time_s=stop - opened,
                    blocks=blocks,
                    index=index,
                    reply=sum(map(len, answers)),
                    signature=sig,
                )
            )
            print(name, method, run, round(stop - opened, 3))
    if len({r["signature"] for r in logs if r["method"] != "text"}) != 1:
        raise ArithmeticError("Different query response")
    return logs


def material(path):
    with Book(path) as b:
        records = [b.at(i) for i in range(b.n)]
        return records, tuple(h.hex() for h in b.ids), b.roles, b.writer


def run(name):
    t0 = perf_counter()
    pilot, train, roles0, _ = material(WORK / "apr_control_peak.vfi")
    model = fit(pilot, len(roles0))
    fit_s = perf_counter() - t0
    before = perf_counter()
    rows, identities, roles, writer = material(WORK / f"{name}_peak.vfi")
    if roles != roles0:
        raise ValueError("Check property spelling")
    seen = set(train)
    fresh = [i for i, h in enumerate(identities) if h not in seen]
    marks = [
        (h, doc.title, doc.lines, [0] * len(roles)) for doc, h in zip(rows, identities, strict=True)
    ]
    print(name, len(rows), "fresh", len(fresh), "fit", fit_s, "load", perf_counter() - before)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        text = Path(tmp) / "source.vfi"
        a = perf_counter()
        plain(text, marks, roles, "text", 8, writer)
        dt = perf_counter() - a
        source = text.stat().st_size
        stats = []
        files = {}
        for subset, index in (("all", list(range(len(rows)))), ("fresh", fresh)):
            if not index:
                continue
            full = subset == "all"
            base = text if full else Path(tmp) / "fresh.vfi"
            if not full:
                plain(base, [marks[i] for i in index], roles, "text", 8, writer)
            for mode in KINDS:
                file = Path(tmp) / f"{mode}-{subset}.vfs"
                a = perf_counter()
                codec = Codec(mode, len(roles), model if mode == "word" else b"")
                codes = [codec.encode(rows[i]) for i in index]
                encoded = perf_counter()
                sizes = store(file, base, codes, codec)
                stopped = perf_counter()
                with Side(file, base) as side:
                    for j, i in enumerate(index):
                        if side.at(j) != rows[i]:
                            raise ArithmeticError(("Decoded a different entry", j, i))
                end = perf_counter()
                if full:
                    files[mode] = file
                nbytes = base.stat().st_size
                repeat = fit_s if mode == "word" else 0
                stats.append(
                    dict(
                        name=name,
                        subset=subset,
                        method=mode,
                        n=len(index),
                        roles=len(roles),
                        compared=len(index) * len(roles),
                        source=nbytes,
                        uncompressed=sum(map(len, codes)),
                        **sizes,
                        stored=nbytes + file.stat().st_size,
                        ratio=file.stat().st_size / nbytes,
                        source_s=dt if full else 0.0,
                        training_s=repeat,
                        encoding_s=encoded - a,
                        storage_s=stopped - encoded,
                        check_s=end - stopped,
                    )
                )
                print(
                    name,
                    subset,
                    mode,
                    nbytes,
                    sizes["total"],
                    round(sizes["total"] / nbytes, 5),
                    round(end - a, 3),
                    flush=True,
                )
        if source != text.stat().st_size:
            raise ArithmeticError("Source file changed")
        write(f"fact_{name}_side", stats)
        timings = evaluate(files, text, rows, ["text", *KINDS], identities, name)
        write(f"fact_{name}_side_read", timings)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        run(job)
