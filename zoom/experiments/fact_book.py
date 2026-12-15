"""Write answer indices once and read their exact endpoints without the neural writer."""

import gc
import hashlib
import random
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import orjson

from src.fact_cache import decode
from src.fact_codec import RELATIONS
from src.fact_compact import FORMATS, Book, key
from src.fact_compact import write as store

from .common import write
from .fact_clock import CHEAP, SIZE, Config, inputs, library
from .fact_data import WORK
from .fact_session import assets


def collection(panel, writer):
    all_sources = {}
    for _i, q in panel:
        for t, doc in q["context"]:
            lines = tuple(doc)
            h = key(t, lines)
            all_sources.setdefault(h, (t, lines))
    if all_sources.keys() != writer.index.keys():
        raise ValueError("Check coverage")
    return [(h, *all_sources[h], writer.index[h]) for h in sorted(all_sources)]


def verify(file, rows):
    start = perf_counter()
    hits = none = unique = 0
    with Book(file) as b:
        if b.n != len(rows) or b.roles != RELATIONS:
            raise ValueError("Check source count")
        for i, (h, t, lines, raw) in enumerate(rows):
            item = b.locate(h)
            if t != item.title or lines != item.lines:
                raise ArithmeticError("Text does not match")
            if b.mode == "text":
                continue
            unique += len(set(map(int, raw)))
            for j, code in enumerate(raw):
                quote = item.quote(j)
                if quote != decode(code, lines):
                    raise ArithmeticError(("Address changed", i, j))
                hits += 1
                none += int(not quote)
        return dict(
            check_s=perf_counter() - start,
            examined=hits,
            empty=none,
            unique=unique,
            source_pages=b.pages,
        )


def query(file, schedule):
    tic = perf_counter()
    answers = []
    with Book(file) as b:
        ready = perf_counter()
        for h, j in schedule:
            x = b.locate(h)
            if b.mode != "text":
                answers.append(orjson.dumps(x.quote(j)))
            else:
                answers.append(orjson.dumps(x.title))
        stop = perf_counter()
        return dict(
            queries=len(answers),
            load_s=ready - tic,
            warm_s=stop - ready,
            pages=b.pages,
            output=sum(map(len, answers)),
            sha256=hashlib.sha256(b"\n".join(answers)).hexdigest(),
        )


def compile_all(name):
    edition, split = name.split("_")
    pilot = split == "control"
    n = 256 if pilot else SIZE
    requests = inputs(edition, split, n)
    reader, setup = assets(edition, Config(CHEAP, "source"))
    charges = library(reader, requests)
    source = collection(requests, reader.writer)
    start = perf_counter()
    count = len(source)
    raw = [x[-1] for x in source]
    stats = dict(
        name=name,
        n=n,
        sources=count,
        entries=len(RELATIONS) * count,
        bytes32=8 * len(RELATIONS) * charges["tokens"],
        bytes64=charges["encoded"],
        prior_s=setup["seconds"],
        **charges,
    )
    if stats["bytes64"] != count * len(RELATIONS) * 8:
        raise ArithmeticError("Missing address")
    write(f"fact_{name}_archive_write", [stats])
    print("write", stats, flush=True)
    del reader, requests, raw
    gc.collect()
    queue = random.Random(2771587)
    agenda = [(queue.choice(source)[0], queue.randrange(len(RELATIONS))) for _ in range(n)]
    info = []
    elapsed = []
    for size in (1, 8, 64):
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            files = {}
            for mode in FORMATS:
                dest = (
                    WORK / f"{name}_peak.vfi"
                    if size == 8 and mode == "mixed"
                    else Path(tmp) / f"{mode}.vfi"
                )
                files[mode] = dest
                s = perf_counter()
                row = store(dest, source, RELATIONS, mode, size, CHEAP)
                row["write_s"] = perf_counter() - s
                row.update(verify(dest, source))
                info.append(dict(name=name, **row))
                print(
                    name,
                    size,
                    mode,
                    row["stored"],
                    row["examined"],
                    round(perf_counter() - start, 3),
                    flush=True,
                )
            for run in range(1 if pilot else 3):
                order = list(FORMATS)
                queue.shuffle(order)
                for k, mode in enumerate(order):
                    result = query(files[mode], agenda)
                    elapsed.append(
                        dict(name=name, block_size=size, run=run, order=k, mode=mode, **result)
                    )
                    print(name, size, mode, run, round(result["warm_s"], 3), flush=True)
    if len({r["sha256"] for r in elapsed if r["mode"] != "text"}) != 1:
        raise ArithmeticError("Different query output")
    write(f"fact_{name}_archive", info)
    write(f"fact_{name}_archive_read", elapsed)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        compile_all(job)
