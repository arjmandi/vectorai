"""Record endpoint choices for fixed cut positions with and without the last messages."""

import sys
import time

import mlx.core as mx
import numpy as np

from src.aspen import MENU as PRIOR
from src.aspen import READERS, SAMPLES
from src.data import CACHE
from src.pine_data import Book, chunks, receipt
from src.poplar import FULL, MENU, fees, layout
from src.poplar_device import read
from src.rowan import check
from src.rowan_data import digest
from src.velocity_store import check_seals

from .ash_read import store
from .common import write
from .pine_read import models

HOME = CACHE / "poplar"


def batch(book, ix, nets, menu):
    pack = book.data.batch(ix)
    prediction = book.inputs(ix, pack)
    paths = {}
    rows = []
    for method, rate, mode in menu:
        k = method, rate
        if k not in paths:
            paths[k] = layout(pack, prediction, method, rate)
        path = paths[k]
        ans = np.stack([read(net, pack, path, mode, method) for net in nets])
        costs = fees(pack, path, mode, method)
        rows.append(dict(answer=ans, **costs))
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def repeat(stage, ask, addr, answer):
    file = CACHE / "aspen" / (stage + ".npz")
    check(digest(file) == receipt("aspen_" + stage + "_reads")[0]["sha256"])
    count = 0
    with np.load(file) as f:
        check(np.array_equal(ask, f["ask"]) and np.array_equal(addr, f["addr"]))
        before = f["answer"]
    for j, key in enumerate(MENU):
        k = ("full", 1.0, "full") if key == FULL else key
        if k in PRIOR:
            check(np.array_equal(answer[j], before[:, PRIOR.index(k)]))
            count += len(ask) * len(READERS)
    check(count == 6 * len(ask) * len(READERS))
    return count


def record(stage, book, nets, menu, home, name, verify):
    d = book.data
    n = 32 if stage == "pilot" else len(d.ask)
    seen = np.zeros(n, bool)
    output = {}
    start = time.monotonic()
    for j, ix in enumerate(chunks(d.lengths[:n])):
        for k, r in batch(book, ix, nets, menu).items():
            if k not in output:
                shape = (*r.shape[:2], n, 6) if k == "answer" else (len(menu), n)
                output[k] = np.empty(shape, dtype=r.dtype)
            if k == "answer":
                output[k][:, :, ix] = r
            else:
                output[k][:, ix] = r
        check(not seen[ix].any())
        seen[ix] = True
        if j % 8 == 0 or seen.all():
            print(stage, j, int(seen.sum()), round(time.monotonic() - start, 3), flush=True)
    check(seen.all() and all(np.isfinite(v).all() for v in output.values()))
    output.update(ask=d.ask[:n], addr=d.addr[:n])
    count = verify(stage, output["ask"], output["addr"], output["answer"]) if verify else 0
    log = dict(
        stage=stage,
        n=n // 2,
        pairs=n,
        readers=len(nets),
        plans=len(menu),
        reproduced=count,
        seconds=time.monotonic() - start,
        **store(home / (stage + ".npz"), output, False),
    )
    print(log, flush=True)
    write(name + "_" + stage + "_reads", [log])


def run(stage):
    check(stage in SAMPLES)
    check_seals(
        "POPLAR-PLAN",
        "POPLAR-CORE",
        "POPLAR-DEVICE",
        "POPLAR-READ-CODE",
        "PINE-CORE",
        "PINE-READER",
        "PINE-FIT",
        "PINE-DATA",
        "MAPLE-OFFERS",
        "PINE-INDEX-TUNE",
        "ASPEN-CORE",
        "ASPEN-DEVICE",
        "ASPEN-" + stage.upper(),
    )
    if stage != "pilot":
        check_seals("POPLAR-PILOT")
    if stage == "check":
        check_seals("POPLAR-TUNE")
    mx.set_cache_limit(160 * 1024**2)
    HOME.mkdir(exist_ok=True, parents=True)
    record(
        stage,
        Book.load("tune" if stage == "pilot" else stage),
        models(False),
        MENU,
        HOME,
        "poplar",
        repeat,
    )


if __name__ == "__main__":
    run(sys.argv[1])
