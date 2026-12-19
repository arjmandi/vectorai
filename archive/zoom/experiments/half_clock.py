"""Time the competing direct and adaptive readers with one raw request and reply schema."""

import gc
import hashlib
import sys
from time import perf_counter

import orjson
import torch
import zstandard as zstd

from src.absence_work import fingerprint
from src.half import NAMES
from src.half_live import Quote
from src.native import extension

from .absence_service import init, parts, path, workload
from .common import write
from .half_fit import student
from .half_grade import choices

ARMS = ("many", *NAMES, "cap_flow_reserve_500", "ends")


def loaded(label, threads):
    if label in NAMES:
        return Quote(student(0, label), choices(0)[label])
    return init("open", label, threads)


def call(service, requests, label):
    answers, stages, bill = service(requests)
    if label in NAMES:
        return answers, stages, bill
    return (
        answers,
        stages * 4,
        dict(
            useful=4 * bill["tokens"],
            padded=4 * bill["padded"],
            available=4 * bill["available"],
            calls=bill["batches"],
            readouts=bill["readouts"],
        ),
    )


def bench(phase, run, arm, queries, threads, serve_fn=loaded, execute=call, job="half"):
    gc.collect()
    tick = perf_counter()
    service = serve_fn(arm, threads)
    start = perf_counter()
    history = []
    packed = []
    wall = 0.0
    for part, (lo, hi) in enumerate(parts(len(queries))):
        before = perf_counter()
        answers, stages, bill = execute(service, queries[lo:hi], arm)
        encoded = orjson.dumps(answers)
        elapsed = perf_counter() - before
        if (
            len(answers) != hi - lo
            or len(answers) != len(stages)
            or bill["useful"] > bill["available"]
        ):
            raise ValueError("Invalid service result")
        wall += elapsed
        packed.append(orjson.dumps((lo, hi, answers, [int(d) for d in stages])))
        history.append(
            dict(
                phase=phase,
                run=run,
                arm=arm,
                threads=threads,
                part=part,
                lo=lo,
                hi=hi,
                n=hi - lo,
                load_s=start - tick,
                serve_s=elapsed,
                cumulative_s=wall,
                total_s=start - tick + wall,
                **bill,
                returned=sum(bool(q[1]) for q in answers),
                response_bytes=len(encoded),
                sha256=hashlib.sha256(encoded).hexdigest(),
            )
        )
    path(job, phase, run, arm).write_bytes(zstd.ZstdCompressor().compress(b"\n".join(packed)))
    print(phase, run, arm, round(start - tick, 4), round(wall, 4), flush=True)
    return history


def main(phase, threads=2):
    torch.set_num_threads(threads)
    for k in ("absence_scan", "absence_queries", "flow_scan"):
        extension(k)
    _, queries, _ = workload("open", phase)
    print(phase, len(queries), fingerprint(queries), flush=True)
    rows = []
    for run in range(1 if phase == "pilot" else 2):
        for arm in ARMS if not run else ARMS[::-1]:
            rows.extend(bench(phase, run, arm, queries, threads))
            write(f"half_{phase}_service", rows)


if __name__ == "__main__":
    main(sys.argv[1])
