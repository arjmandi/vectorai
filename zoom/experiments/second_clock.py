"""Clock each turn separately and jointly from supplied article lists to serialized answers."""

import gc
import hashlib
import io
import random
import sys
from dataclasses import asdict
from itertools import batched
from time import perf_counter

import orjson
import torch
import zstandard as zstd

from src.alter import DIR, records, source
from src.fact_codec import tokenizer
from src.fact_live import Config
from src.intent import alternatives
from src.native import extension
from src.second import follow, initial, select
from src.twowiki import content_id

from .alter_run import CONFIG
from .common import write
from .fact_session import assets, reset
from .fact_targets import CHEAP
from .intent_probe import sample
from .two_live import BATCH, BLOCK, SIZE

SEED = 4193017
LOCAL = "local64-4"
SPECS = {
    "fixed": CONFIG["flow"],
    "direct": CONFIG["local"],
    "short": Config(CHEAP, "batch", "alias", "many", count=4),
    "simple": Config(LOCAL, "batch", "alias", "many", count=4),
    "pair": Config(CHEAP, "pair"),
    "point": Config(LOCAL, "pair"),
    "source": Config(CHEAP, "source"),
}
MAIN = "fixed.reuse"


def policies(name):
    if name not in SPECS:
        raise KeyError(name)
    return ("fresh", "single", "reuse") if name in ("fixed", "direct") else ("fresh", "reuse")


def workload(label):
    first = records("clean")
    last = records("adver")
    if len(first) != 12576 or [r["_id"] for r in first] != [r["_id"] for r in last]:
        raise ArithmeticError("Need the complete paired panel")
    if label not in ("pilot", "test"):
        raise ValueError("Check service")
    include = [
        sample(r["question"]) if label == "pilot" else i >= 4 and not sample(r["question"])
        for i, r in enumerate(last)
    ]
    idx = select(
        [r["question"] for r in first],
        [r["question"] for r in last],
        include,
        count=256 if label == "pilot" else SIZE,
    )
    return idx, [source(first[i]) for i in idx], [source(last[i]) for i in idx]


def file(label, run):
    return DIR / f"second-{label}-{run}.zst"


def stream(label, run):
    with io.BufferedReader(zstd.open(file(label, run), "rb")) as z:
        for line in z:
            yield orjson.loads(line)


def clear():
    reset()
    alternatives.cache_clear()


def setup(name):
    gc.collect()
    tokenizer.cache_clear()
    clear()
    obj, stats = assets("apr", SPECS[name], 2)
    del obj
    return dict(name=name, **stats)


def info(name, stage, j, run, rank, writer, before, seconds, payload, state=(), hits=()):
    diff = {k: v - before[k] for k, v in asdict(writer.work).items()}
    return dict(
        name=name,
        method=stage,
        block=j,
        run=run,
        rank=rank,
        n=len(payload),
        seconds=seconds,
        bytes=sum(map(len, payload)),
        saved=sum(map(len, state)),
        hits=sum(hits),
        **diff,
    )


def bench(label, run, groups):
    rng = random.Random(SEED + run * 13259)
    loaded = {}
    services = {k: assets("apr", v, 2, loaded)[0] for k, v in SPECS.items()}
    bills = []
    out = []
    memory = {k: [] for k in services}
    started = perf_counter()
    for j, (_idx, panel, _) in enumerate(groups):
        order = list(services)
        rng.shuffle(order)
        reply = {name: {} for name in services}
        for rank, name in enumerate(order):
            clear()
            service = services[name]
            before = asdict(service.writer.work)
            data, state, read, save = initial(service, panel, BATCH)
            bills.append(info(name, "first", j, run, rank, service.writer, before, read, data))
            bills.append(
                info(
                    name,
                    "save",
                    j,
                    run,
                    rank,
                    service.writer,
                    asdict(service.writer.work),
                    save,
                    [],
                    state,
                )
            )
            memory[name].append(state)
            reply[name]["first"] = data
        out.append(reply)
        print(label, run, "first", j, round(perf_counter() - started, 2), flush=True)
    # Share immutable model weights only. Each policy begins the second turn with
    # precisely the same earlier article state. The copies are experimental forks.
    jobs = [(k, p) for k in services for p in policies(k)]
    versions = {}
    for k, p in jobs:
        s = assets("apr", SPECS[k], 2, loaded)[0]
        if s.writer.mode != "batch":
            s.writer.index = services[k].writer.index.copy()
        versions[k, p] = s
    for j, (_idx, _, panel) in enumerate(groups):
        rng.shuffle(jobs)
        for rank, (name, p) in enumerate(jobs):
            clear()
            service = versions[name, p]
            before = asdict(service.writer.work)
            data, hits, elapsed = follow(
                service, panel, None if p == "fresh" else memory[name][j], p, BATCH
            )
            bills.append(
                info(name, p, j, run, rank, service.writer, before, elapsed, data, hits=hits)
            )
            out[j][name][p] = data
        print(label, run, "next", j, round(perf_counter() - started, 2), flush=True)
    h = hashlib.sha256()
    path = file(label, run)
    tmp = path.with_suffix(".temporary")
    with zstd.open(tmp, "wb") as save:
        for (indices, _, _), panels in zip(groups, out, strict=True):
            for i, index in enumerate(indices):
                replies = {
                    k + "." + p: orjson.loads(panels[k][p][i])
                    for k in SPECS
                    for p in ("first", *policies(k))
                }
                rec = orjson.dumps((index, replies)) + b"\n"
                h.update(rec)
                save.write(rec)
    tmp.replace(path)
    return bills, h.hexdigest()


def run(label):
    torch.set_num_threads(2)
    for kernel in ("fact_write", "flow_scan", "fact_spans", "fact_order"):
        extension(kernel)
    idx, old, new = workload(label)
    name = "second_" + label + "_"
    groups = list(zip(batched(idx, BLOCK), batched(old, BLOCK), batched(new, BLOCK), strict=True))
    key = hashlib.sha256(
        orjson.dumps(
            [
                (content_id(a["question"]), content_id(b["question"]))
                for a, b in zip(old, new, strict=True)
            ]
        )
    ).hexdigest()
    stats = [setup(n) for n in SPECS]
    write(name + "load", stats)
    print(label, len(old), key, sum(x["seconds"] for x in stats), flush=True)
    logs = []
    outputs = []
    for r in range(1 if label == "pilot" else 2):
        history, signature = bench(label, r, groups)
        logs.extend(history)
        outputs.append(dict(run=r, n=len(old), questions=key, sha256=signature))
        write(name + "blocks", logs)
        write(name + "runs", outputs)
    if len(outputs) == 2 and len({v["sha256"] for v in outputs}) != 1:
        print("Review: repeated predictions differ", flush=True)
    print(outputs, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
