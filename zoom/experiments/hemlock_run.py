"""Time the two-cut reader from resident features onward, without a prior answer or field."""

import sys
from dataclasses import fields
from hashlib import sha256
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.data import CACHE
from src.hemlock import CONTROL, MODES, F, arithmetic, blocks
from src.hemlock_device import run
from src.maple_data import Memory
from src.pine_data import Book, receipt
from src.poplar import layout
from src.rowan import check
from src.velocity_store import check_seals

from .ash_read import store
from .common import write
from .maple_check import model
from .pine_read import models


def fingerprint(*arrays):
    h = sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def reference(book, n):
    p = book.data.batch(np.arange(n))
    v = book.inputs(np.arange(n), p)
    path = layout(p, v, "heat", F)
    return p, v, path


def assess(n, mode, values, ref, sg):
    compact = mode.endswith("_flat")
    reply, pick, v, path, widths, pair, stats = values
    mac = arithmetic(widths, pair, compact)
    full = mode in CONTROL
    if n == 2048:
        code = "flat" if compact else "rectangle"
        name = "full" if full else ("outgoing" if mode.startswith("sort") else "same")
        check(mac == int(sg[code][name]))
    p, v0, base = ref
    if full:
        check(v is None and path is None and (widths == p.bill[:, None]).all())
    else:
        if n == 2048:
            check(
                np.array_equal(v, v0)
                and all(
                    np.array_equal(getattr(path, k.name), getattr(base, k.name))
                    for k in fields(path)
                )
            )
        check(p.surviving(path.keep, reply).all())
    check(
        (reply[:, 0] == 0).all()
        and (reply[:, 2] - reply[:, 1] <= 30).all()
        and (reply[:, 2] > reply[:, 1]).all()
    )
    return dict(
        **stats,
        mac=mac,
        widths=fingerprint(widths),
        groups=fingerprint(*pair),
        forecasts="none" if full else fingerprint(v),
        support="none" if full else fingerprint(path.keep, path.first, path.early),
        winner=fingerprint(pick),
        answer=fingerprint(reply),
    )


def main(stage):
    check(stage in ("pilot", "tune", "check"))
    check_seals(
        "HEMLOCK-PLAN",
        "HEMLOCK-CORE",
        "HEMLOCK-DEVICE",
        "HEMLOCK-RUN",
        "MAPLE-CORE",
        "MAPLE-DATA",
        "MAPLE-CHECK-CODE",
        "MAPLE-FIT",
        "PINE-INDEX-TUNE",
        "MAPLE-OFFERS",
        "POPLAR-CORE",
        "POPLAR-DEVICE",
        "PINE-FIT",
        "PINE-READER",
        "SEQUOIA-COUNTS",
        "SEQUOIA-CORE",
    )
    if stage != "pilot":
        check_seals("HEMLOCK-PILOT")
    if stage == "check":
        check_seals("HEMLOCK-TUNE", "HEMLOCK-CHOICE")
    pilot = stage == "pilot"
    split = "check" if stage == "check" else "tune"
    n = 128 if pilot else 2048
    mx.set_cache_limit(160 * 1024**2)
    root = CACHE / "hemlock"
    root.mkdir(exist_ok=True, parents=True)
    file = root / (stage + ".npz")
    sg = {
        r["format"]: r
        for r in receipt("sequoia_summary")
        if r["stage"] == split
        and float(r["rate"]) == F
        and int(r["batch"]) == 32
        and int(r["align"]) == 8
    }
    book = Book.load(split)
    d = book.data
    t = clock()
    nets = models(False)
    mx.synchronize()
    s = clock()
    predictor = model()
    mx.synchronize()
    u = clock()
    memory = Memory.load(d)
    m = clock()
    setup = dict(
        weights=s - t,
        selector=u - s,
        memory=m - u,
        doc_size=int(memory.doc.nbytes),
        query_size=int(memory.query.nbytes + memory.term.nbytes + memory.gate.nbytes),
    )
    print("prepared", setup, flush=True)
    ref = reference(book, n)
    for mode in MODES:
        run(d, memory, predictor, nets, mode, 64)
    logs = []
    answers = []
    for i, plan in enumerate(blocks()[:1] if pilot else blocks()):
        for slot, mode in enumerate(plan):
            values = run(d, memory, predictor, nets, mode, n)
            metrics = assess(n, mode, values, ref, sg)
            answers.append(values[0].copy())
            logs.append(dict(stage=stage, block=i, slot=slot, mode=mode, n=n, **metrics))
            print(
                stage,
                i,
                mode,
                *[
                    round(metrics[k], 5)
                    for k in ("seconds", "field", "plan", "reader", "join", "finish")
                ],
                flush=True,
            )
            del values
    aux = dict(answer=np.stack(answers), ask=d.ask[:n], addr=d.addr[:n])
    log = dict(
        stage=stage,
        pairs=n,
        rounds=max(z["block"] for z in logs) + 1,
        **setup,
        **store(file, aux, False),
    )
    print(log, flush=True)
    write("hemlock_" + stage + "_reads", [log])
    write("hemlock_" + stage + "_runs", logs)


if __name__ == "__main__":
    main(sys.argv[1])
