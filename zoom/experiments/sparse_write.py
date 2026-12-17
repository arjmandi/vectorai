"""Accelerated BGE baseline. The book writer accepts no questions or answer keys."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import CACHE, RESULTS
from src.defer_service import QueryEngine
from src.fable_encoder import unit
from src.guten import Shelf, check
from src.guten_encoder import encode
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_capture import fingerprint
from .guten_data import catalog, inputs
from .guten_encode import load
from .reader_replay import records

HOME = CACHE / "sparse"
KINDS = ("passage", "child")


def prepare(encoder, passages):
    t = clock()
    shelf = Shelf.build(passages)
    local = [shelf.local(i) for i in range(len(shelf.lo))]
    u = clock()
    arrays = {}
    stats = {"layout": u - t}
    for key, texts in zip(KINDS, (passages, local), strict=True):
        arrays[key], info = encode(encoder, texts)
        stats.update({key + "_" + k: v for k, v in info.items()})
    stats["seconds"] = clock() - t
    return arrays, stats


def compare(old, new):
    check(
        old.ndim == 2
        and old.shape == new.shape
        and old.dtype == new.dtype == np.float16
        and old.shape[1] > 0
    )
    ref, alt = (x.astype("d") for x in (old, new))
    for x in (ref, alt):
        check(np.isfinite(x).all() and (np.abs(np.linalg.norm(x, axis=1) - 1) < 0.001).all())
    # Half the squared distance between unit vectors avoids cancellation near one.
    a, b = (x / np.linalg.norm(x, axis=1, keepdims=True) for x in (ref, alt))
    dist = np.square(a - b).sum(1) * 0.5
    check(np.all(np.linalg.norm(unit(new), axis=1) > 0.999))
    return dict(
        entries=old.size,
        changed=int(np.count_nonzero(old != new)),
        rows_changed=int(np.count_nonzero((old != new).any(1))),
        cosine=float(dist.sum()),
        max_cosine=float(dist.max()),
        delta=float(np.abs(ref - alt).max()),
    )


def check_counts(old, new):
    for k in KINDS:
        for s in ("count", "bytes", "pieces", "chunks", "peak", "padded", "calls"):
            key = k + "_" + s
            check(int(old[key]) == new[key], key)


def paths(m):
    p = HOME / (m["book"] + "-fp16.npz")
    return p, p.with_suffix(".json")


def restore(m, row):
    file, _ = paths(m)
    check(row["book"] == m["book"] and m["input"] == row["input"])
    check(row["sha"] == digest(file) and int(row["size"]) == file.stat().st_size)
    with np.load(file, allow_pickle=False) as g:
        z = dict(g)
    check(set(z) == set(KINDS))
    for k in KINDS:
        check(z[k].shape == (int(row[k + "_count"]), 384) and z[k].dtype == np.float16)
    return z


def record(m, ref, encoder, model, pilot):
    file, log = paths(m)
    check(ref["book"] == m["book"] and ref["input"] == m["input"])
    if pilot or not log.exists():
        t = clock()
        book = inputs(m)
        reading = clock() - t
        data, bill = prepare(encoder, book.chunks)
        check_counts(ref, bill)
        before, baseline = load(m)
        check(before["sha"] == ref["sha"])
        for k in KINDS:
            drift = compare(baseline[k], data[k])
            bill.update({k + "_" + s: v for s, v in drift.items()})
        info = dict(
            book=m["book"],
            input=m["input"],
            model=model,
            reference=ref["sha"],
            loading=reading,
            previous=sum(float(ref[s + "_seconds"]) for s in KINDS),
            **bill,
        )
        if pilot:
            return info
        t = clock()
        temp = file.with_suffix(".writing")
        with temp.open("xb") as h:
            np.savez(h, **data)
        temp.replace(file)
        info.update(saving=clock() - t, sha=digest(file), size=file.stat().st_size)
        with log.open("x") as h:
            json.dump(info, h)
    info = json.loads(log.read_bytes())
    check(info["reference"] == ref["sha"] and info["model"] == model)
    check_counts(ref, info)
    restore(m, info)
    return info


def main(pilot):
    import mlx.core as mx

    from src.net import Net

    check_seals(
        "SPARSE-WRITE-PLAN",
        "SPARSE-WRITE-CODE",
        "GUTEN-BGE",
        "GUTEN-READ",
        "GUTEN-ENCODER",
        "DEFER-LIVE-CODE",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    tag = "sparse_write_pilot" if pilot else "sparse_write"
    check(not (RESULTS / (tag + ".csv")).exists())
    ref = {m["book"]: m for m in records("guten_bge")}
    model = fingerprint(["bge"])
    t = clock()
    encoder = QueryEngine(Net("bge", mx.float16))
    mx.synchronize()
    setup = clock() - t
    first = catalog("train")[0]
    warm = record(first, ref[first["book"]], encoder, model, True)
    print("first", warm, flush=True)
    if pilot:
        write(tag, [warm])
        return
    check_seals("SPARSE-WRITE-PILOT")
    start = clock()
    rows = []
    for m in catalog("test"):
        row = record(m, ref[m["book"]], encoder, model, False)
        rows.append(row)
        print(
            len(rows),
            row["book"],
            round(row["seconds"], 3),
            round(row["previous"], 2),
            round(clock() - start, 2),
            flush=True,
        )
    check(len(rows) == 60)
    write(tag, rows)
    write(tag + "_device", [dict(model=model, setup=setup, warm=warm["seconds"], books=len(rows))])
    print("cost", *[sum(t[k] for t in rows) for k in ("previous", "seconds", "saving", "loading")])


if __name__ == "__main__":
    check(sys.argv[1:] in (["pilot"], ["run"]))
    main(sys.argv[1] == "pilot")
