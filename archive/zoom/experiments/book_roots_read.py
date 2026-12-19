"""Produce reference-free rankings and exact nested displays in isolated processes."""

import json
import sys
import time

import numpy as np

from src.book_roots import (
    BASE,
    BOOKS,
    CACHE,
    OLD,
    OUT,
    check,
    dest,
    emit,
    encoded,
    folder,
    guard,
    on_disk,
    original,
    publish,
    read,
    receipt,
    rows,
    save,
    seals,
    sha,
    stamp,
)
from src.book_roots_read import (
    MODEL,
    RAWDIRECT,
    Record,
    compact,
    measured,
    verify_labels,
)
from src.native import extension
from src.novel_control_place import signals

from .novel_control_inputs import paths, signal_loader

READ_SEALS = (*BASE, "BOOK-ROOTS-GRIDS-PLAN", "BOOK-ROOTS-GRIDS-CODE", "BOOK-ROOTS-READ-CODE")
COSTS = ("times", "stages")
PROOFS = ("score", "trace", "bounds", "probes")


def inputs(b, path):
    needed = () if path == "model" else ("raw",)
    obj = encoded(b, ("ask", "graph", *needed))
    if path == "raw":
        src = next(k for k in rows("novel_controls_inputs") if int(k["book"]) == b)
        for k, r in paths(b).items():
            if k in ("scores", "path", "cross", "roles", "scatter"):
                check(sha(r) == src[k + "_sha"])
    return obj


def raw(b, data):
    q = data["ask"]["hidden"]
    h = data["raw"]["hidden"]
    words = data["graph"]["words"]
    out = Record(b, words, len(q), RAWDIRECT)
    z, sec = measured(np.matmul, q, h.T)
    out.add("unpacked", z, np.arange(len(h), dtype="i"), sec)
    saved = signal_loader(b)
    for entry in signals(saved):
        if entry.label in RAWDIRECT:
            out.add(entry.label, entry.x, entry.ids, "")
    return out, [], []


def address(stage, b):
    return dest("predictions_" + stage, b)


def secure(stage, batch):
    allowed = [
        folder("receipts"),
        folder("graph"),
        folder("ask"),
        folder("predictions_" + stage),
        OUT / "book_roots_write.csv",
        OUT / "novel_controls_inputs.csv",
    ]
    if stage == "raw":
        allowed.append(folder("raw"))
        for b in batch:
            allowed.extend(
                v
                for k, v in paths(b).items()
                if k in ("scores", "path", "cross", "roles", "scatter")
            )
    guard([CACHE, OLD / "tmp", OUT], allowed)


def load(stage, b):
    path = address(stage, b)
    record = on_disk(stage + "_export", b)["score"][0]
    check(record["book"] == b and record["sha"] == sha(path))
    data = read(path)
    check(stamp(data) == record["values"])
    return data


def one(b, path, nets, act):
    before = time.perf_counter()
    a = inputs(b, path)
    meta = on_disk("write", b)["record"]
    if act != "pilot":
        old = next(r for r in rows("book_roots_write") if int(r["book"]) == b)
        check(all(str(v) == old[k] for k, v in meta.items()))
    ready = time.perf_counter()
    if path == "model":
        out, levels, probes = compact(b, a["graph"], a["ask"]["hidden"], *nets)
    else:
        out, levels, probes = raw(b, a)
    data = out.pack()
    finished = time.perf_counter()
    if act == "pilot":
        print(out.proofs, probes[-1:], flush=True)
        print(path, "trial", b, len(data["labels"]), stamp(data), finished - ready, flush=True)
        return
    dst = address(path, b)
    save(dst, data, act)
    sha_file = sha(dst)
    score = dict(
        book=b,
        path=path,
        n=len(out.caps["short"]),
        methods=len(data["orders"]),
        values=stamp(data),
        sha=sha_file,
        bytes=dst.stat().st_size,
    )
    times = dict(
        book=b,
        path=path,
        load=ready - before,
        read=finished - ready,
        store=time.perf_counter() - finished,
    )
    report = dict(
        score=[score],
        trace=out.summary,
        bounds=out.proofs,
        probes=probes,
        times=[times],
        stages=out.cost,
        levels=levels,
    )
    obj = json.loads(json.dumps(report, default=lambda v: v.item(), allow_nan=False))
    if act == "verify":
        initial = on_disk(path + "_export", b)
        for k in PROOFS:
            check(obj[k] == initial[k], b, path, k)
    publish(receipt(path + "_" + act, b), obj)
    print(
        path, act, b, len(data["labels"]), round(times["read"], 3), score["values"][:16], flush=True
    )


def merge(act):
    stages = ["model", "raw"]
    records = {
        (step, p, b): on_disk(p + "_" + step, b)
        for step in ("export", "verify")
        for p in stages
        for b in BOOKS
    }
    for path in stages:
        for b in BOOKS:
            a = load(path, b)
            check(list(a["labels"]) == list(MODEL if path == "model" else RAWDIRECT))
            for k in PROOFS:
                check(records["export", path, b][k] == records["verify", path, b][k])
    for key in (*PROOFS, *COSTS, "levels"):
        todo = ("export",) if key in PROOFS else ("export", "verify")
        values = []
        for step in todo:
            for p in stages:
                for b in BOOKS:
                    for q in records[step, p, b][key]:
                        values.append(q if key in PROOFS else dict(phase=step, **q))
        print(act, key, len(values), flush=True)
        emit(key, values, act)


def run(stage, act, *keys):
    seals(*READ_SEALS)
    if act != "pilot":
        seals("BOOK-ROOTS-WRITE")
    if stage == "merge":
        return merge(act)
    check(stage in ("model", "raw") and act in ("pilot", "export", "verify"))
    batch = tuple(map(int, keys)) or BOOKS
    check(set(batch) <= set(BOOKS))
    verify_labels()
    extension("novel_control")
    models = ()
    if stage == "model":
        import torch

        extension("book_roots")
        torch.set_num_threads(1)
        f, m = original("field", "memory")
        models = ((f, m), f.load(), f.load(OLD / "output" / "regression.npz"))
        print("torch", torch.__version__, "numpy", np.__version__, flush=True)
    secure(stage, batch)
    for b in batch:
        if act != "pilot" and receipt(stage + "_" + act, b).exists():
            load(stage, b)
            print(stage, act, b, "completed earlier", flush=True)
            continue
        one(b, stage, models, act)
        if act == "pilot":
            return


if __name__ == "__main__":
    run(*sys.argv[1:])
