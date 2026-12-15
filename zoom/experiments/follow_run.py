"""Apply a new question to a saved first reply or the same articles with no conversation."""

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
from src.follow import EMPTY, Saved, locations, views
from src.follow_live import fresh, programs, reuse, settle
from src.twowiki import separated

from .alter_run import CONFIG
from .alter_run import stream as original
from .common import write
from .fact_session import assets, reset


def file(name, arm):
    return DIR / f"follow-{name}-{arm}.jsonl.zst"


def stream(name, arm):
    with io.BufferedReader(zstd.open(file(name, arm), "rb")) as z:
        for line in z:
            yield orjson.loads(line)


def run(arm):
    start = perf_counter()
    torch.set_num_threads(1)
    reset()
    model, meta = assets("apr", CONFIG[arm], 1)
    clean = [separated(source(row))[0] for row in records("clean")]
    paid = [
        Saved.from_answer(a, b).encode() for a, b in zip(clean, original("clean", arm), strict=True)
    ]
    print(
        arm, "loaded", len(paid), sum(map(len, paid)), round(perf_counter() - start, 2), flush=True
    )
    for name in ("clean", "adver"):
        items = clean if name == "clean" else [separated(source(row))[0] for row in records(name)]
        temp = file(name, arm).with_suffix(".temporary")
        start = perf_counter()
        sha = hashlib.sha256()
        audits = []
        with zstd.open(temp, "wb") as saved:
            for j, group in enumerate(batched(zip(items, paid, strict=True), 128)):
                questions = [q for q, w in group]
                queries = programs(model, questions)
                direct, checks = fresh(model, questions, queries, controls=True)
                reply = direct
                seen = [None] * len(group)
                if name == "adver":
                    store = [Saved.decode(w) for q, w in group]
                    seen = reuse(model, questions, queries, store)
                    reply = settle(model, questions, queries, seen)
                changes = answered = reused = leaf = compare = 0
                for q, d, new, extra, cached, final in zip(
                    questions, queries, direct, checks, seen, reply, strict=True
                ):
                    for observation in [new, final]:
                        locations(observation, views(q))
                        detail(q, wire(observation), 2)
                    if not cached and wire(new) != wire(final):
                        changes += 1
                    status = dict(
                        path=d.source,
                        leaf=d.leaf,
                        role=d.frame.left,
                        roots=d.frame.named,
                        compare=d.compare,
                        operation=d.operation,
                        seen=bool(cached),
                    )
                    row = orjson.dumps([new, extra, cached or EMPTY, final, status]) + b"\n"
                    saved.write(row)
                    sha.update(row)
                    reused += int(bool(cached))
                    leaf += int(d.leaf)
                    compare += int(d.compare)
                    answered += int(bool(new[0]))
                audits.append(
                    dict(
                        panel=name,
                        reader=arm,
                        batch=j,
                        n=len(questions),
                        leaf=leaf,
                        compare=compare,
                        paid=reused,
                        answers=answered,
                        unpaid_drift=changes,
                    )
                )
                if j % 25 == 0:
                    print(name, arm, j, round(perf_counter() - start, 2), flush=True)
        temp.replace(file(name, arm))
        info = dict(
            panel=name,
            reader=arm,
            n=len(items),
            load=meta["seconds"],
            seconds=perf_counter() - start,
            bytes_paid=sum(map(len, paid)) if name == "adver" else 0,
            leaf=sum(x["leaf"] for x in audits),
            compare=sum(x["compare"] for x in audits),
            paid=sum(x["paid"] for x in audits),
            unpaid_drift=sum(x["unpaid_drift"] for x in audits),
            sha256=sha.hexdigest(),
        )
        if sum(x["n"] for x in audits) != len(items):
            raise ArithmeticError("Lost a request")
        write(f"follow_{name}_{arm}_batches", audits)
        write(f"follow_{name}_{arm}_run", [info])
        print(info, flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        if key not in ("flow", "local"):
            raise ValueError("Check writer")
        run(key)
