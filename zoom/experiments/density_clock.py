"""Start with an empty service. Report literal output equivalence at every prefix."""

import gc
import hashlib
import sys
from collections import Counter
from time import perf_counter

import orjson
import torch

from src.absence_work import fingerprint
from src.density import METHODS, build, expand, payload
from src.native import extension

from .absence_fit import restore
from .absence_grade import decisions
from .absence_service import parts, workload
from .common import write


def chunks(requests, base):
    if base:
        yield from parts(len(requests))
    else:
        for i in range(0, len(requests), 512):
            yield i, min(len(requests), i + 512)


def measure(rounds, name, run, threads):
    gc.collect()
    start = perf_counter()
    d = decisions("closed")["flow_many"]
    service = build(name, restore("flow", "many"), d)
    setup = perf_counter() - start
    bill = Counter()
    log = []
    total = 0.0
    prefix = 0
    size = 0
    output = []
    h = hashlib.sha256()
    for r, questions in enumerate(rounds, 1):
        fresh = 0.0
        for j, (a, b) in enumerate(chunks(questions, r == 1)):
            tick = perf_counter()
            answers, _, cost = service(questions[a:b])
            data = orjson.dumps(answers)
            seconds = perf_counter() - tick
            if len(answers) != b - a or any(v is None for v in answers):
                raise ArithmeticError("Missing answer")
            total += seconds
            fresh += seconds
            size += len(data)
            prefix += b - a
            h.update(data)
            bill.update(cost)
            log.append(
                dict(
                    method=name,
                    run=run,
                    round=r,
                    block=j,
                    served=prefix,
                    n=b - a,
                    read_s=seconds,
                    elapsed=setup + total,
                    bytes=len(data),
                    sources=cost["sources"],
                    digest=h.hexdigest(),
                )
            )
        output.append(
            dict(
                method=name,
                run=run,
                round=r,
                n=len(questions),
                threads=threads,
                served=prefix,
                setup_s=setup,
                read_s=total,
                elapsed=setup + total,
                new_s=fresh,
                sources=bill["sources"],
                padded=bill["padded"],
                bytes=size,
                digest=h.hexdigest(),
            )
        )
        if r in (1, 4, 8, 16, 25):
            print(name, run, r, prefix, round(total + setup, 4), flush=True)
    amount, encoding = payload(name, service)
    storage = dict(method=name, run=run, bytes=amount, format=encoding)
    return log, output, storage


def check(records, labels):
    ref = None
    for name in labels:
        runs = sorted({x["run"] for x in records if x["method"] == name})
        if not runs:
            raise ValueError("Method missing")
        for r in runs:
            digests = [
                (v["served"], v["digest"]) for v in records if v["method"] == name and v["run"] == r
            ]
            if not digests or ref is not None and ref != digests:
                raise ArithmeticError((name, r, "Response changed"))
            ref = digests
    return ref[-1]


def main(job, threads=2):
    torch.set_num_threads(threads)
    for k in ("absence_scan", "absence_queries", "flow_scan"):
        extension(k)
    _, first, _ = workload("closed", job)
    rounds = list(expand(first))
    full = [q for batch in rounds for q in batch]
    if len(full) != len(set(full)):
        raise ValueError("Duplicate service request")
    source_count = len({(q.title, q.sentence) for q in first})
    if len(full) != 25 * source_count:
        raise ArithmeticError("Wrong number of addresses")
    print(job, source_count, len(full), fingerprint(full), flush=True)
    orders = [METHODS, tuple(reversed(METHODS)), METHODS[3:] + METHODS[:3]]
    if job == "pilot":
        orders = orders[:1]
    blocks = []
    paths = []
    memory = []
    for run, names in enumerate(orders):
        for name in names:
            detail, record, storage = measure(rounds, name, run, threads)
            blocks.extend(detail)
            paths.extend(record)
            memory.append(storage)
    prefix = "density_" + job + "_"
    write(prefix + "blocks", blocks)
    write(prefix + "times", paths)
    write(prefix + "memory", memory)
    end, digest = check(blocks, METHODS)
    if end != len(full):
        raise ArithmeticError("Incomplete last round")
    write(
        prefix + "input",
        [
            dict(
                phase=job,
                n=len(full),
                keys=source_count,
                first=len(first),
                assignments=fingerprint(full),
                digest=digest,
                runs=len(orders),
                methods=len(METHODS),
            )
        ],
    )
    print(end, digest, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
