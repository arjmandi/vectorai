"""Frozen readers on the altered questions and altered contexts. No test scoring."""

import hashlib
import io
import sys
from itertools import batched
from time import perf_counter

import orjson
import torch
import zstandard as zstd

from src.alter import DIR, keys, records, source
from src.fact_live import Config, detail
from src.twowiki import separated

from .common import write
from .fact_session import assets, reset
from .fact_targets import CHEAP

CONFIG = {
    "flow": Config(CHEAP, "batch", "average", "many", screen=False),
    "local": Config("local64-4", "batch", "average", "many", screen=False),
    "peak": Config(CHEAP, "batch", "average"),
    "fresh": Config(CHEAP, "batch", "average", prior=False),
}


def arms(name):
    if name in ("clean", "adver"):
        return tuple(CONFIG)
    return ("flow", "local")


def file(name, arm):
    return DIR / f"{name}-{arm}.jsonl.zst"


def stream(name, arm):
    with io.BufferedReader(zstd.open(file(name, arm), "rb")) as z:
        for line in z:
            yield orjson.loads(line)


def run(name, arm, loaded, data, threads=1):
    reset()
    model, meta = assets("apr", CONFIG[arm], threads, loaded)
    out = file(name, arm)
    temp = out.with_suffix(".temporary")
    start = perf_counter()
    fingerprint = hashlib.sha256()
    n = checks = 0
    with zstd.open(temp, "wb") as saved:
        for batch in batched(data, 128):
            group = [(i, fields) for i, fields in enumerate(batch)]
            result = model.batch(group)
            for x, payload in zip(batch, result, strict=True):
                detail(separated(x)[0], payload, 2)
                checks += len(orjson.loads(payload)[1])
                fingerprint.update(payload + b"\n")
                saved.write(payload + b"\n")
                n += 1
            if n == 128 or n % 4096 == 0:
                print(name, arm, n, round(perf_counter() - start, 3), flush=True)
    if n != 12576:
        raise ArithmeticError("Lost questions")
    temp.replace(out)
    info = dict(
        panel=name,
        reader=arm,
        n=n,
        locations=checks,
        seconds=perf_counter() - start,
        load=meta["seconds"],
        sha256=fingerprint.hexdigest(),
    )
    print(name, arm, info, flush=True)
    return info


if __name__ == "__main__":
    torch.set_num_threads(1)
    loaded = {}
    for task in sys.argv[1:]:
        for name in keys(task):
            inputs = [source(x) for x in records(name)]
            timings = [run(name, arm, loaded, inputs) for arm in arms(name)]
            write(f"alter_{name}_run", timings)
            del inputs
