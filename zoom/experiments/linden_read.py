"""Rebuild the stored content and record every new answer before grading."""

import sys
from hashlib import sha256
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.guten import check
from src.linden import HOME, MODES, Store
from src.linden_bill import PLANS, READERS, charges
from src.linden_net import infer, initial, inputs, restore_fit
from src.pine_data import Book, chunks
from src.poplar import MENU, layout
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write


def earlier(stage, book):
    file = HOME.parent / "poplar" / (stage + ".npz")
    check(digest(file) == table("poplar_" + stage + "_reads")[0]["sha256"])
    with np.load(file) as h:
        check(np.array_equal(h["ask"], book.data.ask) and np.array_equal(h["addr"], book.data.addr))
        return dict(h)


def readout(book, cache, networks, ix):
    pack = book.data.batch(ix)
    pred = book.inputs(ix, pack)
    scores = []
    totals = []
    for method, rate, _ in PLANS:
        path = layout(pack, pred, method, rate)
        totals.append(charges(pack, path))
        values = []
        for mode, net in zip(READERS, networks, strict=True):
            z = () if mode == "previous" else cache.messages(book.data.addr[ix], pack, path, mode)
            output = np.asarray(infer(net, *inputs(pack, path, z)))
            values.append(pack.choose(path.scatter(output), path.keep))
        scores.append(values)
    return dict(
        answer=np.asarray(scores), **{k: np.stack([t[k] for t in totals]) for k in totals[0]}
    )


def run(stage, action):
    check(stage in ("tune", "check") and action in ("export", "verify"))
    base = (
        "LINDEN-PLAN",
        "LINDEN-CHECK-PLAN",
        "LINDEN-CORE",
        "LINDEN-DEVICE",
        "LINDEN-BILL",
        "LINDEN-READ-CODE",
        "PINE-INDEX-TUNE",
        "MAPLE-OFFERS",
        "POPLAR-CORE",
        "POPLAR-DEVICE",
        "POPLAR-" + stage.upper(),
    )
    more = ["LINDEN-" + k.upper() + "-FIT" for k in MODES]
    if action == "verify":
        more.append("LINDEN-" + stage.upper() + "-READ")
    if stage == "check":
        more.append("LINDEN-TUNE-READ")
    check_seals(*base, *more)
    t = clock()
    book = Book.load(stage)
    before = earlier(stage, book)
    h = Store.load(book.data)
    stamp = sha256(h.ptr.tobytes())
    stamp.update(memoryview(h.code))
    nets = [restore_fit(m)[0] for m in MODES] + [initial("none")[0]]
    mx.eval([q.w for q in nets])
    if stage == "tune":
        check(all(table("linden_fit_" + m)[0]["tune"] == stamp.hexdigest() for m in MODES))
    n = len(book.data.ask)
    check(n == 2048 and len(nets) == len(READERS))
    dest = HOME / (stage + "-reads.npz")
    key = "linden_" + stage + "_read"
    if action == "verify":
        log = table(key)[0]
        check(digest(dest) == log["sha"] and stamp.hexdigest() == log["bank"])
        with np.load(dest) as f:
            known = dict(f)
    output = {}
    fired = np.zeros(n, bool)
    setup = clock() - t
    for j, ix in enumerate(chunks(book.data.lengths)):
        if action == "verify" and j not in (0, 15, 32, 63):
            continue
        row = readout(book, h, nets, ix)
        for k, r in row.items():
            shape = (len(PLANS), len(READERS), n, 6) if k == "answer" else (len(PLANS), n)
            if k not in output:
                output[k] = np.zeros(shape, dtype=r.dtype)
            if k == "answer":
                output[k][:, :, ix] = r
            else:
                output[k][:, ix] = r
            if action == "verify":
                alt = known[k][:, :, ix] if k == "answer" else known[k][:, ix]
                check(np.array_equal(alt, r))
        check(not fired[ix].any())
        fired[ix] = True
        if j % 8 == 0 or j == 63:
            print(stage, action, j, int(fired.sum()), round(clock() - t, 3), flush=True)
    if action == "verify":
        check(fired.sum() == 128)
        output = known
    else:
        check(fired.all())
        output.update(ask=book.data.ask, addr=book.data.addr)
    check(
        np.array_equal(output["ask"], book.data.ask)
        and np.array_equal(output["addr"], book.data.addr)
    )
    check(all(np.isfinite(v).all() for v in output.values()))
    same = 0
    for i, plan in enumerate(PLANS):
        if plan not in MENU:
            continue
        k = MENU.index(plan)
        check(np.array_equal(output["answer"][i, -1], before["answer"][k, 1]))
        for metric in before:
            if metric not in ("answer", "ask", "addr"):
                check(np.array_equal(output[metric][i], before[metric][k]))
        same += n
    check(same == 4 * n)
    sha = save(dest, output)
    if action == "export":
        write(
            key,
            [
                dict(
                    stage=stage,
                    n=n // 2,
                    plans=len(PLANS),
                    models=len(nets),
                    pairs=n,
                    initial_reproduced=same,
                    setup=setup,
                    elapsed=clock() - t,
                    bank=stamp.hexdigest(),
                    bank_bytes=h.code.nbytes,
                    sha=sha,
                    bytes=dest.stat().st_size,
                )
            ],
        )
    check(table(key)[0]["sha"] == sha)
    print("verified", stage, action, same, sha, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
