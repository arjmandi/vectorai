"""Accelerated preparation. No known answers or marked positions are needed."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS
from src.guten import Shelf, check
from src.pool import DIM, PLANS, WRITERS, encode, memory, write_book
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import catalog, inputs
from .pool_data import HASHES, HOME, PINS, fetch
from .reader_replay import records


def path(m, k):
    return HOME / (m["book"] + "-" + k + "-vectors.npz")


def restore(m, r):
    k = r["model"]
    f = path(m, k)
    check(r["book"] == m["book"] and r["input"] == m["input"])
    check(
        HASHES[k]["model.safetensors"] == r["weights"]
        and r["sha"] == digest(f)
        and int(r["size"]) == f.stat().st_size
    )
    with np.load(f, allow_pickle=False) as handle:
        raw = dict(handle)
    check(set(raw) == {"child", "passage", "lift", "late", "question"})
    for key, x in raw.items():
        n = (
            int(r["child_count"])
            if key in ("child", "late")
            else (30 if key == "question" else int(m["passages"]))
        )
        check(x.dtype == np.dtype("f2") and x.shape == (n, DIM))
        check((np.abs(np.linalg.norm(x.astype("f"), axis=1) - 1) <= 0.001).all())
    for method in PLANS:
        check(sum(x.nbytes for x in memory(raw, method).values()) == int(r["retained"]))
    return raw


def run_book(m, engine, slot, local_first, trial=False):
    k = engine.name
    f = path(m, k)
    g = f.with_suffix(".json")
    if not g.exists() or trial:
        start = clock()
        book = inputs(m)
        shelf = Shelf.build(book.chunks)
        opened = clock() - start
        z, bill = write_book(engine, shelf, local_first)
        z["question"], _, q = encode(engine, book.questions)
        check(int(m["words"]) == shelf.n and len(z["question"]) == 30)
        row = dict(
            book=m["book"],
            split=m["split"],
            input=m["input"],
            model=k,
            weights=HASHES[k]["model.safetensors"],
            slot=slot,
            child_first=int(local_first),
            opened=opened,
            **bill,
        )
        row.update({"question_" + s: v for s, v in q.items()})
        if trial:
            return row
        stage = f.with_suffix(".pending")
        start = clock()
        with stage.open("wb") as stream:
            np.savez(stream, **z)
        stage.replace(f)
        row.update(saving=clock() - start, size=f.stat().st_size, sha=digest(f))
        with g.open("x") as stream:
            json.dump(row, stream)
    row = json.loads(g.read_bytes())
    check(row["model"] == k and row["slot"] == slot and row["child_first"] == int(local_first))
    restore(m, row)
    return row


def sequence(spine):
    for i, m in enumerate(spine):
        for slot, k in enumerate(WRITERS if i % 2 == 0 else WRITERS[::-1]):
            yield m, k, slot, (i // 2 + slot) % 2 == 1


def verify():
    check_seals(
        "POOL-WRITE-CODE", "POOL-WRITE", "POOL-PLAN", "POOL-CORE", "POOL-PARITY", "GUTEN-DATA"
    )
    check_seals("RADIAL-LISTS")
    info = {v["book"]: v for v in records("radial_lists")}
    rows = records("pool_write")
    check(len(rows) == 200)
    for (m, k, slot, child_first), r in zip(sequence(catalog()), rows, strict=True):
        check(
            (m["book"], m["split"], m["input"], k, slot, int(child_first))
            == (
                r["book"],
                r["split"],
                r["input"],
                r["model"],
                int(r["slot"]),
                int(r["child_first"]),
            )
        )
        check(r["weights"] == HASHES[k]["model.safetensors"])
        check(int(r["passage_count"]) == int(m["passages"]) and int(r["question_count"]) == 30)
        check(int(r["child_count"]) == int(info[m["book"]]["checked"]))
        check(int(r["retained"]) == 2 * DIM * (int(r["child_count"]) + int(m["passages"])))
        for tag in ("passage_", "child_", "question_"):
            check(
                int(r[tag + "count"]) <= int(r[tag + "chunks"])
                and int(r[tag + "pieces"]) <= int(r[tag + "padded"])
            )
            check(
                float(r[tag + "seconds"]) >= float(r[tag + "base"]) >= float(r[tag + "forward"]) > 0
            )
            check(
                abs(float(r[tag + "seconds"]) - float(r[tag + "base"]) - float(r[tag + "extra"]))
                < 1e-8
            )
        b = float(r["child_base"]) + float(r["child_layout"])
        for method, expected in [
            ("local", b + float(r["child_lift"])),
            ("late", float(r["passage_seconds"])),
            ("separate", b + float(r["passage_base"])),
        ]:
            check(abs(float(r[method]) - expected) < 1e-8)
    print("verified", len(rows))


def main(pilot):
    from src.pool_engine import Engine

    check_seals(
        "POOL-PLAN",
        "POOL-CORE",
        "POOL-PARITY-CODE",
        "POOL-PARITY",
        "POOL-WRITE-CODE",
        "GUTEN-DATA",
        "RADIAL-LISTS",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    tag = "pool_write" + ("_pilot" if pilot else "")
    check(not (RESULTS / (tag + ".csv")).exists())
    nets = {}
    meta = []
    for k in WRITERS:
        start = clock()
        folder = fetch(k)
        nets[k] = Engine(k, folder)
        elapsed = clock() - start
        warm = run_book(catalog("train")[0], nets[k], 0, False, True)
        meta.append(
            dict(
                model=k,
                revision=PINS[k][1],
                weights=HASHES[k]["model.safetensors"],
                size=(folder / "model.safetensors").stat().st_size,
                setup=elapsed,
                warm=warm["passage_seconds"] + warm["local"] + warm["question_seconds"],
            )
        )
        print("warm", meta[-1], flush=True)
    if not pilot:
        check_seals("POOL-WRITE-PILOT")
    rows = []
    for m, k, slot, child_first in sequence(catalog("train")[1:2] if pilot else catalog()):
        r = run_book(m, nets[k], slot, child_first, pilot)
        rows.append(r)
        print(
            len(rows),
            m["book"],
            k,
            *(round(r[v], 4) for v in PLANS),
            r["passage_peak"],
            r["child_peak"],
            flush=True,
        )
    write(tag, rows)
    write(tag + "_device", meta)
    print("saved", tag, len(rows), flush=True)


if __name__ == "__main__":
    check(sys.argv[1:] in (["pilot"], ["run"], ["verify"]))
    if sys.argv[1] == "verify":
        verify()
    else:
        main(sys.argv[1] == "pilot")
