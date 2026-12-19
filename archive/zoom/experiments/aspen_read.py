"""Record only predicted answers and costs in the frozen context intervention."""

import sys
import time

import mlx.core as mx
import numpy as np

from src.aspen import CONFIG, FULL, MENU, READERS, SAMPLES, SELECTION, Layouts, bill
from src.aspen_device import bank, restore
from src.data import CACHE
from src.pine_data import Book, chunks, receipt, shipment
from src.pine_reader import infer
from src.rowan import check
from src.rowan_data import digest
from src.velocity_store import check_seals

from .ash_read import store
from .common import write
from .pine_read import models, plans

HOME = CACHE / "aspen"


def file(stage):
    check(stage in SAMPLES)
    return HOME / (stage + ".npz")


def record(net, pack, segments, layouts, pilot):
    table, full = bank(net, pack, segments)
    if pilot:
        test = net.forward(mx.array(pack.ids), mx.array(pack.types), mx.array(pack.valid))
        check(np.array_equal(np.asarray(test), full))
    teacher = pack.choose(full)
    n = len(pack.ids)
    yield dict(
        answer=teacher,
        available=np.ones(n, bool),
        maximum=np.zeros(n),
        mean=np.zeros(n),
        **bill(pack, None, FULL),
    )
    for path in layouts:
        layout = path.layout
        selected = layout.keep.copy()
        selected[:, 0] = True
        available = pack.surviving(layout.keep, teacher)
        target = pack.choose(full, layout.keep)
        check(np.array_equal((target[:, 1:3] == teacher[:, 1:3]).all(1), available))
        for plan in CONFIG:
            y = full if plan.name == "masked" else restore(net, path, table, plan)
            if pilot and plan.name == "omit":
                z = infer(net, *map(mx.array, layout.inputs()))
                check(np.array_equal(layout.scatter(np.asarray(z)), y))
            a = pack.choose(y, layout.keep)
            check(pack.surviving(layout.keep, a).all())
            diff = np.abs(y - full) * selected[:, :, None]
            yield dict(
                answer=a,
                available=available,
                maximum=diff.max((1, 2)).astype(float),
                mean=diff.sum((1, 2), dtype=float) / (2 * selected.sum(1)),
                **bill(pack, path, plan),
            )


def run(stage):
    check(stage in SAMPLES)
    pilot = stage == "pilot"
    split = "tune" if pilot else stage
    check_seals(
        "ASPEN-PLAN",
        "ASPEN-CORE",
        "ASPEN-DEVICE",
        "ASPEN-READ-CODE",
        "PINE-CORE",
        "PINE-READER",
        "PINE-READ",
        "PINE-FIT",
        "PINE-DATA",
        "MAPLE-OFFERS",
        "PINE-INDEX-TUNE",
    )
    if not pilot:
        check_seals("ASPEN-PILOT")
    if stage == "check":
        check_seals("ASPEN-TUNE")
    mx.set_cache_limit(160 * 1024**2)
    HOME.mkdir(exist_ok=True, parents=True)
    book = Book.load(split)
    d = book.data
    n = 32 if pilot else len(d.ask)
    nets = models(False)
    out = {}
    seen = np.zeros(n, bool)
    start = time.monotonic()
    for j, ix in enumerate(chunks(d.lengths[:n])):
        pack = d.batch(ix)
        forecast = book.inputs(ix, pack)
        docs = [d.passage.tokens(i) for i in d.addr[ix]]
        paths = [Layouts.make(pack, forecast, method, rate) for method, rate in SELECTION]
        for idx, net in enumerate(nets):
            data = list(record(net, pack, docs, paths, pilot))
            check(len(data) == len(MENU))
            for name in data[0]:
                v = np.stack([r[name] for r in data])
                check(np.isfinite(v).all())
                if name not in out:
                    out[name] = np.empty((len(READERS), len(MENU), n, *v.shape[2:]), v.dtype)
                out[name][idx][:, ix] = v
        check(not seen[ix].any())
        seen[ix] = True
        if j % 4 == 0 or seen.all():
            print(stage, j, int(seen.sum()), round(time.monotonic() - start, 3), flush=True)
    check(seen.all())
    out.update(ask=d.ask[:n], addr=d.addr[:n])
    count = 0
    if stage == "check":
        before = shipment(False)
        check(receipt("pine_read")[0]["sha256"] == digest(before))
        with np.load(before) as f:
            baseline = f["answer"]
            check(np.array_equal(f["ask"], out["ask"]) and np.array_equal(f["addr"], out["addr"]))
        for key, (s, r, m) in enumerate(MENU):
            if m in ("full", "omit"):
                check(np.array_equal(out["answer"][:, key], baseline[plans().index((s, r))]))
                count += n * len(READERS)
    lengths = np.diff(d.passage.ptr)
    seconds = time.monotonic() - start
    log = dict(
        stage=stage,
        questions=n // 2,
        pairs=n,
        plans=len(MENU),
        readers=len(READERS),
        reproduced=count,
        paragraphs=len(lengths),
        pieces=int(lengths.sum()),
        bytes_per_position=12 * 2 * 384 * 2,
        complete_bytes=int(lengths.sum()) * 12 * 2 * 384 * 2,
        seconds=seconds,
        **store(file(stage), out, False),
    )
    print(log, flush=True)
    write("aspen_" + stage + "_reads", [log])


if __name__ == "__main__":
    run(sys.argv[1])
