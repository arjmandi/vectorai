"""Run a fresh question and account for every paid reply used as a substitute."""

import hashlib
import io
import sys
from itertools import batched
from time import perf_counter

import orjson
import torch
import zstandard as zstd

from src.alter import DIR, records, source
from src.fact_live import detail, wire
from src.follow import Saved, locations, views
from src.intent_live import alternative, compile_all, query
from src.twowiki import separated

from .alter_run import CONFIG
from .alter_run import stream as baseline
from .common import write
from .fact_session import assets, reset


def file(name, arm):
    return DIR / f"intent-{name}-{arm}.jsonl.zst"


def stream(name, arm):
    with io.BufferedReader(zstd.open(file(name, arm), "rb")) as z:
        for line in z:
            yield orjson.loads(line)


def run(arm):
    reset()
    torch.set_num_threads(1)
    reader, meta = assets("apr", CONFIG[arm], 1)
    clean = [separated(source(r))[0] for r in records("clean")]
    paid = [
        Saved.from_answer(q, v).encode() for q, v in zip(clean, baseline("clean", arm), strict=True)
    ]
    for name in ("clean", "adver"):
        start = perf_counter()
        problems = clean if name == "clean" else [separated(source(r))[0] for r in records(name)]
        temp = file(name, arm).with_suffix(".tmp")
        batches = []
        h = hashlib.sha256()
        with zstd.open(temp, "wb") as saved:
            for j, items in enumerate(batched(zip(problems, paid, strict=True), 128)):
                group = [q for q, _ in items]
                programs = compile_all(reader, group)
                immediate, _ = query(reader, group, programs)
                if name == "adver":
                    store = [Saved.decode(data) for _, data in items]
                    warm, hit = query(reader, group, programs, store, "reuse")
                else:
                    warm, hit = immediate, [False] * len(group)
                audit = dict(
                    panel=name,
                    reader=arm,
                    batch=j,
                    n=len(group),
                    hits=sum(hit),
                    leaf=0,
                    compare=0,
                    indirect=0,
                    miss_drift=0,
                )
                for q, d, fresh, later, found in zip(
                    group, programs, immediate, warm, hit, strict=True
                ):
                    for item in (fresh, later):
                        locations(item, views(q))
                        detail(q, wire(item), 2)
                    indirect, uncertain = alternative(reader, q, d)
                    audit["leaf"] += int(d.leaf)
                    audit["compare"] += int(d.compare)
                    audit["indirect"] += int(indirect)
                    audit["miss_drift"] += int(not found and wire(fresh) != wire(later))
                    flags = dict(
                        path=d.source,
                        leaf=d.leaf,
                        role=d.frame.left,
                        roots=d.frame.named,
                        compare=d.compare,
                        operation=d.operation,
                        seen=found,
                        indirect=indirect,
                        uncertain=uncertain,
                    )
                    row = orjson.dumps((fresh, later, flags)) + b"\n"
                    saved.write(row)
                    h.update(row)
                batches.append(audit)
                if not j % 32:
                    print(name, arm, j, round(perf_counter() - start, 2), flush=True)
        if sum(x["n"] for x in batches) != 12576:
            raise ValueError("Missing or repeated batch")
        temp.replace(file(name, arm))
        result = dict(
            panel=name,
            reader=arm,
            n=len(problems),
            load=meta["seconds"],
            seconds=perf_counter() - start,
            sha256=h.hexdigest(),
            **{
                k: sum(x[k] for x in batches)
                for k in ("hits", "leaf", "compare", "indirect", "miss_drift")
            },
        )
        write(f"intent_{name}_{arm}_batches", batches)
        write(f"intent_{name}_{arm}_run", [result])
        print(result, flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        if key not in ("flow", "local"):
            raise ValueError("Unknown reader")
        run(key)
