"""Interleaved end-to-end CPU runs from unordered supplied articles to serialized answers."""

import gc
import hashlib
import random
import resource
import sys
from dataclasses import asdict
from itertools import batched
from time import perf_counter

import orjson
import zstandard as zstd

from src.fact_cache import Work
from src.fact_codec import tokenizer
from src.fact_live import Config, detail
from src.fact_read import Request
from src.native import extension
from src.two_roles import source_key
from src.twowiki import separated

from .common import write
from .fact_roster import stored
from .fact_session import assets, reset
from .fact_targets import CHEAP, DEEP
from .two_live import BATCH, BLOCK, PASSES, SIZE, population
from .two_titles import tasks

SEED = 315327
LOCAL = "local64-4"
ALIAS = Config(CHEAP)
GRAPH = Config(CHEAP, "pair", "average")


def policies(group):
    if group == "peak":
        return dict(
            pair=ALIAS,
            fresh=Config(CHEAP, "fresh"),
            blind=Config(CHEAP, "fresh", screen=False),
            source=Config(CHEAP, "source"),
            raw=Config(CHEAP, "raw"),
            prepaid=Config(CHEAP, "source", prepay=True),
            none=Config(CHEAP, "batch", method="memory"),
            novel=Config(CHEAP, prior=False),
            direct=Config(LOCAL),
            observe=Config(CHEAP, route="observe"),
            graph=GRAPH,
        )
    if group == "many":
        return dict(
            pair=ALIAS,
            graph=GRAPH,
            flow=Config(CHEAP, "batch", "alias", "many"),
            short=Config(CHEAP, "batch", "alias", "many", count=4),
            direct=Config(LOCAL, "batch", "alias", "many"),
            full=Config(CHEAP, "batch", "alias", "many", screen=False),
            average=Config(CHEAP, "batch", "average", "many"),
            fixed=Config(CHEAP, "batch", "average", "many", screen=False),
        )
    if group == "size":
        return dict(
            pair=ALIAS,
            direct=Config(LOCAL),
            flow128=Config("flow128-4"),
            local128=Config("local128-4"),
            attention=Config(DEEP),
        )
    if group == "switch":
        return dict(
            graph=GRAPH,
            attention=Config(DEEP, "pair", "average"),
            **{
                a: Config(CHEAP, "batch", "average", a)
                for a in ("none", "all", "confidence", "risk", "joint")
            },
        )
    raise ValueError(group)


def inputs(release, split, n):
    if split == "dev":
        return population(release, split, n)
    if split not in ("fit", "control"):
        raise ValueError(split)
    return [
        (
            i,
            dict(
                question=q.question,
                context=list(zip(q.titles, q.sentences, strict=True)),
                supporting_facts=[],
            ),
        )
        for i, (q, _) in enumerate(tasks(split, n, release))
    ]


def library(obj, panel):
    """First collection write under the prepaid contract, including all distractors."""
    start = perf_counter()
    records = {}
    count = 0
    for _, q in panel:
        for t, doc in q["context"]:
            lines = tuple(doc)
            h = source_key(t, lines)
            if h not in records:
                records[h] = Request(t, lines, "director", h, False, (), 0, 0, 0)
            elif records[h].name != t or records[h].lines != lines:
                raise ValueError("Check content identity")
            count += 1
    sorted_ = tuple(records[h] for h in sorted(records))
    middle = perf_counter()
    for part in batched(sorted_, 2048):
        obj.writer.write(part)
    stop = perf_counter()
    payload = sum(len(orjson.dumps((a.name, a.lines))) + 1 for a in sorted_)
    packed = zstd.ZstdCompressor(level=5)
    compressed = sum(
        len(packed.compress(b"".join(orjson.dumps((v.name, v.lines)) + b"\n" for v in group)))
        for group in batched(sorted_, 2048)
    )
    return dict(
        raw=count,
        bodies=len(records),
        seconds=stop - start,
        addresses=middle - start,
        neural=stop - middle,
        raw_text=payload,
        compressed=compressed,
        **asdict(obj.writer.work),
    )


def describe(session):
    info = dict.fromkeys(
        (
            "questions",
            "bytes",
            "backup",
            "slots",
            "prior",
            "refined",
            "candidates",
            "purchase",
            "route",
            "read",
            "serialize",
        ),
        0,
    )
    info.update(session.stats)
    for name, obj in (("primary", session.writer), ("secondary", session.teacher)):
        stats = asdict(obj.work) if obj else asdict(Work())
        info.update({name + "_" + k: v for k, v in stats.items()})
    return info


def timed(obj, chunk):
    reset()
    prior = describe(obj)
    start = perf_counter()
    payload = []
    for group in batched(chunk, BATCH):
        payload.extend(obj.batch(group))
    finish = perf_counter()
    work = describe(obj)
    if len(payload) != len(chunk):
        raise ArithmeticError("Missing request")
    return payload, dict(seconds=finish - start, **{k: v - prior[k] for k, v in work.items()})


def zoom(chunk, payload):
    # Already emitted decisions. Retain the supplied articles in their natural order.
    t0 = perf_counter()
    source = [separated(q)[0] for _, q in chunk]
    result = {"reindex": perf_counter() - t0}
    for level in (1, 2, 3):
        start = perf_counter()
        written = [
            orjson.dumps(detail(q, blob, level)) for q, blob in zip(source, payload, strict=True)
        ]
        result["s" + str(level)] = perf_counter() - start
        result["bytes" + str(level)] = sum(map(len, written))
    return result


def cold(release, configs, warm):
    setup = []
    for k, c in configs.items():
        gc.collect()
        tokenizer.cache_clear()
        reset()
        obj, info = assets(release, c)
        tic = perf_counter()
        obj.batch(warm)
        setup.append(
            dict(
                method=k,
                **info,
                **{"config_" + option: value for option, value in asdict(c).items()},
                warmup_questions=len(warm),
                warmup=perf_counter() - tic,
            )
        )
        del obj
    return setup


def run(release, split, group, number=0, repeat=0):
    pilot = split == "control"
    if split not in ("control", "dev"):
        raise ValueError("Check partition")
    n = number or (512 if pilot else SIZE)
    rounds = repeat or (1 if pilot else PASSES)
    if not pilot and (n != SIZE or rounds != PASSES):
        raise ValueError("Published service uses fixed workload")
    q = inputs(release, split, n)
    warm = inputs(release, "fit", 8)
    if len(q) != n or len(set(i for i, _x in q)) != n:
        raise ValueError("Check requests")
    name = release + "_" + split
    root = f"fact_{name}_live_{group}"
    policies_ = policies(group)
    import torch

    torch.set_num_threads(2)
    for kernel in ("fact_write", "flow_scan", "fact_spans", "fact_order"):
        extension(kernel)
    setup = cold(release, policies_, warm)
    write(root + "_load", setup)
    start = perf_counter()
    print(root, "load", sum(s["seconds"] for s in setup), flush=True)
    stats = []
    builds = []
    views = []
    seen = {}
    signatures = []
    for r in range(rounds):
        tag = "live_" + group + "_" + str(r)
        rng = random.Random(SEED + 1709 * r)
        target = stored(name, tag)
        tmp = target.with_suffix(".temporary.zst")
        loaded = {}
        sessions = {k: assets(release, c, loaded=loaded)[0] for k, c in policies_.items()}
        for k, c in policies_.items():
            if c.prepay:
                build = library(sessions[k], q)
                builds.append(dict(method=k, run=r, **build))
                print(root, k, "build", build["bodies"], build["seconds"], flush=True)
        gc.collect()
        with zstd.open(tmp, "wb") as save:
            for j, batch in enumerate(batched(q, BLOCK)):
                order = list(policies_)
                rng.shuffle(order)
                payloads = {}
                for rank, k in enumerate(order):
                    answers, usage = timed(sessions[k], batch)
                    payloads[k] = answers
                    stats.append(dict(run=r, block=j, rank=rank, method=k, **usage))
                    if k == "pair" and group == "peak":
                        views.append(dict(run=r, block=j, n=len(batch), **zoom(batch, answers)))
                for idx, (sequence, _) in enumerate(batch):
                    row = {}
                    for k in policies_:
                        value = payloads[k][idx]
                        key = hashlib.sha256(value).digest()
                        base = seen.setdefault((k, sequence), key)
                        if base != key:
                            raise ArithmeticError(
                                ("Repeated prediction changed", r, j, k, sequence)
                            )
                        row[k] = orjson.loads(value)
                    save.write(orjson.dumps((sequence, row)) + b"\n")
                print(
                    root,
                    r,
                    j,
                    sum(s["questions"] for s in stats if s["method"] == order[0]),
                    round(perf_counter() - start, 2),
                    flush=True,
                )
        tmp.replace(target)
        digest = hashlib.sha256()
        for (k, i), v in sorted(seen.items()):
            digest.update(orjson.dumps([k, i]))
            digest.update(v)
        signatures.append(
            dict(
                run=r,
                questions=n,
                methods=len(sessions),
                digest=digest.hexdigest(),
                maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
        del loaded, sessions
        reset()
        gc.collect()
    for key, rows in (
        ("blocks", stats),
        ("prepay", builds),
        ("zoom", views),
        ("checks", signatures),
    ):
        if rows:
            write(root + "_" + key, rows)
    for k in policies_:
        billed = sum(s["seconds"] for s in stats if s["method"] == k) / rounds
        prepay = sum(s["seconds"] for s in builds if s["method"] == k) / rounds
        print(root, k, billed, prepay, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:4], *map(int, sys.argv[4:]))
