"""Read the current edition alone. Share identical inputs only inside a single panel."""

import hashlib
import io
import sys
from itertools import batched
from time import perf_counter

import orjson
import torch
import zstandard as zstd

from src.alter import CHANGES, DIR, keys, records, source
from src.fact_live import detail, wire
from src.lead import MODES, prepare
from src.twowiki import separated

from .alter_run import CONFIG
from .common import write
from .fact_session import assets, reset
from .lead_fit import restore

READERS = {**dict.fromkeys(MODES, "flow"), "local": "local"}


def panels(task):
    if task == "all":
        return ["clean", *CHANGES]
    if task == "adver":
        raise KeyError("No matching question")
    return keys(task)


def path(panel):
    if panel not in ("clean", *CHANGES):
        raise KeyError(panel)
    return DIR / f"lead-{panel}.jsonl.zst"


def stream(panel):
    with io.BufferedReader(zstd.open(path(panel), "rb")) as z:
        for line in z:
            yield orjson.loads(line)


def modes(reader):
    return [k for k, v in READERS.items() if v == reader]


def key(mode):
    return "combined" if mode == "local" else mode


def requests(group, plans, reader):
    todo = {}
    for i, (q, options) in enumerate(zip(group, plans, strict=True)):
        for mode in modes(reader):
            choice = options[key(mode)]
            address = i, choice.offsets
            if address not in todo:
                todo[address] = choice.inputs(q.question)
    return todo


def run(net, price, name, inputs, cache):
    reset()
    models = {k: assets("apr", CONFIG[k], 1, cache)[0] for k in ("flow", "local")}
    registry = models["flow"].registry.answers
    if not registry:
        raise ValueError("Training prior unavailable")
    tmp = path(name).with_suffix(".tmp")
    digest = hashlib.sha256()
    n = views = calls = locations = 0
    start = perf_counter()
    with zstd.open(tmp, "wb") as save:
        for group in batched(inputs, 128):
            questions = [separated(v)[0] for v in group]
            plans = list(prepare(questions, net, registry, price))
            evaluations = [{} for _ in plans]
            for reader, model in models.items():
                queue = requests(questions, plans, reader)
                pos = {}
                for block in batched(queue.items(), 128):
                    payload = model.batch([(j, row) for j, (_, row) in enumerate(block)])
                    calls += len(payload)
                    for (address, _), response in zip(block, payload, strict=True):
                        pos[address] = orjson.loads(response)
                for i, (q, options) in enumerate(zip(questions, plans, strict=True)):
                    for mode in modes(reader):
                        choice = options[key(mode)]
                        answer = choice.verify(pos[i, choice.offsets])
                        detail(q, wire(answer), 2)
                        locations += len(answer[1])
                        evaluations[i][mode] = (choice.offsets, answer)
                        views += 1
            for result in evaluations:
                raw = orjson.dumps(result) + b"\n"
                digest.update(raw)
                save.write(raw)
            n += len(group)
            if n == 128 or n % 4096 == 0:
                print(name, n, views, calls, round(perf_counter() - start, 3), flush=True)
    if n != 12576 or views != n * len(READERS):
        raise ValueError("Missing responses")
    tmp.replace(path(name))
    meta = dict(
        panel=name,
        n=n,
        predictions=views,
        runs=calls,
        addresses=locations,
        seconds=perf_counter() - start,
        bytes=path(name).stat().st_size,
        sha256=digest.hexdigest(),
    )
    print(meta, flush=True)
    write(f"lead_{name}_run", [meta])


def main(tasks):
    torch.set_num_threads(1)
    net, price = restore()
    cache = {}
    for task in tasks:
        for name in panels(task):
            run(net, price, name, [source(x) for x in records(name)], cache)


if __name__ == "__main__":
    main(sys.argv[1:])
