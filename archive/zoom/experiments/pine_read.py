"""Record the two readers' choices without consulting human target strings."""

import sys
import time

import mlx.core as mx
import numpy as np

from src.net import Net
from src.pine import FRACTIONS, MAIN, SELECTORS, Layout, predict, visible
from src.pine_data import Book, chunks, shipment
from src.pine_reader import read, restore
from src.rowan import check
from src.rowan_data import digest
from src.velocity_store import check_seals

from .common import write


def plans():
    return (("full", 1.0), *((m, f) for f in FRACTIONS for m in SELECTORS))


def models(pilot):
    tuned = Net("reader")
    restore(tuned, pilot)
    return (Net("reader"), tuned)


def positions(m, f, y, n):
    if m == "full":
        return (2 * visible(n)).astype("i1")
    return predict(y, n, m, f)


def full_read(net, pack):
    z = net.forward(mx.array(pack.ids), mx.array(pack.types), mx.array(pack.valid))
    return pack.choose(np.array(z.astype(mx.float32)))


def readout(book, nets, ix):
    pack = book.data.batch(ix)
    v = book.inputs(ix, pack)
    baseline = full_read(nets[0], pack)
    active = {}
    for m, f in plans():
        cost = positions(m, f, v, pack.length)
        layout = Layout.make(pack, cost)
        changed = np.zeros(len(ix), bool)
        if m == MAIN:
            active[f] = cost
        if m in ("matched", "nested"):
            if m == "matched":
                for j in (1, 2):
                    check(np.array_equal((cost >= j).sum(1), (active[f] >= j).sum(1)))
            else:
                changed = np.any(active[f] != cost, axis=1)
        available = pack.surviving(layout.keep, baseline)
        bills = layout.bill()
        choice = np.stack([read(net, pack, layout) for net in nets])
        if m == "full":
            check(np.array_equal(choice[0], baseline) and available.all())
        same = np.all(choice[:, :, 1:3] == baseline[None, :, 1:3], axis=2)
        check(not np.any(same & ~available))
        yield dict(answer=choice, possible=available, repair=changed, **bills)


def run(pilot):
    check_seals(
        "OAK-CORE",
        "OAK-AGREEMENT",
        "PINE-PLAN",
        "PINE-CORE",
        "PINE-READER",
        "PINE-DATA",
        "PINE-FIT-CODE",
        "PINE-READ-CODE",
        "PINE-PILOT" if pilot else "PINE-FIT",
        "PINE-INDEX-TUNE" if pilot else "MAPLE-OFFERS",
    )
    book = Book.load("tune" if pilot else "check")
    n = 32 if pilot else len(book.data.ask)
    nets = models(pilot)
    before = time.perf_counter()
    saved = {}
    visited = np.zeros(n, bool)
    for j, ix in enumerate(chunks(book.data.lengths[:n])):
        packet = list(readout(book, nets, ix))
        check(len(packet) == len(plans()) and not visited[ix].any())
        for field in packet[0]:
            data = np.stack([z[field] for z in packet])
            if field not in saved:
                other = (len(plans()), 2, n, 6) if field == "answer" else (len(plans()), n)
                saved[field] = np.empty(other, dtype=data.dtype)
            if field == "answer":
                saved[field][:, :, ix, :] = data
            else:
                saved[field][:, ix] = data
        visited[ix] = True
        if j % 5 == 0:
            print(
                "batch",
                j,
                int(visited.sum()),
                n,
                round(time.perf_counter() - before, 3),
                flush=True,
            )
    check(visited.all() and np.isfinite(saved["answer"]).all())
    saved.update(ask=book.data.ask[:n], addr=book.data.addr[:n])
    file = shipment(pilot)
    if file.exists():
        with np.load(file) as old:
            check(
                set(old.files) == set(saved)
                and all(np.array_equal(old[k], v) for k, v in saved.items())
            )
    else:
        tmp = file.with_suffix(".temporary.npz")
        np.savez(tmp, **saved)
        tmp.replace(file)
    record = dict(
        questions=n // 2,
        pairs=n,
        plans=len(plans()),
        models=len(nets),
        decisions=n * len(nets) * len(plans()),
        seconds=time.perf_counter() - before,
        bytes=file.stat().st_size,
        sha256=digest(file),
    )
    print("verified", record, flush=True)
    write("pine_tiny" if pilot else "pine_read", [record])


if __name__ == "__main__":
    run({"pilot": True, "export": False}[sys.argv[1]])
