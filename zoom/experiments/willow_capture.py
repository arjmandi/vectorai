"""Recreate and fingerprint the directions used to produce the original measured field."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import CACHE, RESULTS
from src.fable_encoder import unit
from src.grove import CELLS, DIM, MODEL, SCALES, SOURCE, normalized, write_book
from src.grove_code import certificate, encode, scores
from src.guten import Shelf, check
from src.pool import memory
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .grove_capture import load as original
from .guten_data import catalog, inputs
from .pool_data import fetch
from .pool_lists import load as candidate
from .pool_write import restore
from .reader_replay import records

HOME = CACHE / "willow"
TYPES = {1: "one", 2: "two", 4: "four", 8: "eight"}


def paths(m):
    p = HOME / (m["book"] + "-ref.npy")
    return p, p.with_suffix(".json")


def sources():
    return (
        {r["book"]: r for r in records("pool_write") if r["model"] == MODEL},
        {r["book"]: r for r in records("grove_capture")},
        {r["book"]: r for r in records("pool_lists")},
    )


def context(m, data):
    tables, _, indices = data
    tag = m["book"]
    old = restore(m, tables[tag])
    q = unit(old["question"]).astype("d")
    ix = candidate(m, indices[tag])[2][SOURCE]["ids"]
    check(ix.shape == (30, 32) and q.shape == (30, DIM))
    check((np.diff(np.sort(ix, axis=1), axis=1) > 0).all())
    check(ix.min() >= 0 and ix.max() < len(old["late"]))
    return q, ix, memory(old, "late")


def read(m, info):
    f, g = paths(m)
    summary = json.loads(g.read_bytes())
    check(
        str(summary["book"]) == str(m["book"])
        and m["input"] == summary["input"]
        and summary["split"] == m["split"]
    )
    if info is not None:
        check({k: str(v) for k, v in summary.items()} == info)
    check(f.stat().st_size == summary["bytes"] and digest(f) == summary["sha"])
    a = np.load(f, allow_pickle=False)
    check(a.dtype == np.float16 and a.shape == (summary["regions"], CELLS, DIM))
    check(np.isfinite(a).all() and (np.abs(a) <= 1).all())
    return a, summary


def generate(m, engine, data):
    t = clock()
    book = inputs(m)
    shelf = Shelf.build(book.chunks)
    base, cells, item = write_book(engine, shelf)
    maps = {}
    for s in SCALES:
        maps[s], _ = normalized(cells, base["child"], s)
    del cells
    u = clock()
    q, ix, old = context(m, data)
    code = data[1][m["book"]]
    v, z = original(m, code)
    check(all(np.array_equal(old[k], base[k]) for k in old))
    diff = {}
    for s in SCALES:
        a = maps[s][ix]
        score = np.einsum("nd,nmkd->nmk", q, a, dtype="d")
        e = np.abs(score - z[TYPES[s]][:, :, 0]).max()
        check(e <= 5e-6)
        diff["error" + str(s)] = float(e)
    target = maps[CELLS]
    check((np.abs(target) <= 1).all())
    anchor = base["child"]
    codes = encode(target[ix].reshape(-1, CELLS, DIM), anchor[ix].reshape(-1, DIM), 1)
    batch = np.arange(ix.size).reshape(ix.shape)
    proof = certificate(target[ix], anchor[ix], q, codes.subset(batch))
    for j in (0, 1):
        for k, r in proof[j].items():
            old = v["proof"][j][k]
            check(
                old == r if not isinstance(r, float) else np.isclose(old, r, rtol=1e-11, atol=1e-12)
            )
    h = scores(target[ix], q)
    top = h.argmax(-1)
    ties = (h == h.max(-1, keepdims=True)).sum(-1) > 1
    summary = dict(
        book=m["book"],
        split=m["split"],
        input=m["input"],
        original=code["sha"],
        prior=code["original"],
        lists=code["lists"],
        regions=len(target),
        selected=len(np.unique(ix)),
        sites=ix.size,
        dim=DIM,
        exact=target.nbytes,
        initial=proof[1]["correct"],
        ties=int(ties.sum()),
        first=int((top == 0).sum()),
        choices=int(top.sum()),
        **diff,
        write=u - t,
        check=clock() - u,
        neural=item["forward"],
    )
    return summary, target


def build(m, engine, data):
    f, g = paths(m)
    if not g.exists():
        info, x = generate(m, engine, data)
        stage = f.with_suffix(".stage")
        with stage.open("wb") as file:
            np.save(file, x, allow_pickle=False)
        stage.replace(f)
        info.update(sha=digest(f), bytes=f.stat().st_size)
        with g.open("x") as h:
            json.dump(info, h)
    _, r = read(m, None)
    check(r["original"] == data[1][m["book"]]["sha"])
    return r


def verify():
    check_seals("WILLOW-CAPTURE", "WILLOW-PILOT")
    ref = {
        r["book"]: r
        for r in records("grove_capture_proof")
        if r["kind"] == "relative" and r["plane"] == "1"
    }
    for m, c, r in zip(catalog(), records("grove_capture"), records("willow_capture"), strict=True):
        check(all(m[k] == r[k] == c[k] for k in ("book", "split", "input")))
        check(
            c["sha"] == r["original"] and c["original"] == r["prior"] and c["lists"] == r["lists"]
        )
        check(int(r["dim"]) == DIM and int(r["sites"]) == 960 and r["regions"] == c["regions"])
        check(
            int(r["exact"]) == int(r["regions"]) * CELLS * DIM * 2
            and int(r["bytes"]) >= int(r["exact"])
        )
        check(32 <= int(r["selected"]) <= min(int(r["regions"]), 960))
        check(0 <= int(r["first"]) <= 960 and 0 <= int(r["choices"]) <= 7 * 960)
        check(
            r["initial"] == ref[m["book"]]["correct"]
            and all(0 <= float(r["error" + str(i)]) <= 5e-6 for i in SCALES)
        )
        check(len(bytes.fromhex(r["sha"])) == 32 and 0 <= int(r["ties"]) <= 960)
    print("verified", len(ref), "sources")


def main(action):
    check_seals(
        "WILLOW-PLAN",
        "WILLOW-CAPTURE-CODE",
        "GROVE-CORE",
        "GROVE-CAPTURE-CODE",
        "GROVE-CAPTURE",
        "POOL-CORE",
        "POOL-PARITY",
        "POOL-WRITE-CODE",
        "POOL-WRITE",
        "POOL-LISTS-CODE",
        "POOL-LISTS",
        "GUTEN-DATA",
    )
    if action == "verify":
        verify()
        return
    import mlx.core as mx

    from src.pool_engine import Engine

    HOME.mkdir(exist_ok=True, parents=True)
    tag = "willow_" + ("pilot" if action == "pilot" else "capture")
    check(not (RESULTS / (tag + ".csv")).exists())
    source = sources()
    t = clock()
    engine = Engine(MODEL, fetch(MODEL))
    mx.synchronize()
    u = clock()
    first = catalog("train")[0]
    warm, _ = generate(first, engine, source)
    device = dict(weights=source[0][first["book"]]["weights"], setup=u - t, warm=clock() - u)
    if action == "pilot":
        out = [warm]
    else:
        check_seals("WILLOW-PILOT")
        out = []
        for m in catalog():
            r = build(m, engine, source)
            out.append(r)
            print(
                "written",
                len(out),
                m["book"],
                r["regions"],
                r["initial"],
                r["ties"],
                round(clock() - u, 1),
                flush=True,
            )
    write(tag, out)
    write(tag + "_device", [device])
    print("finished", len(out), device)


if __name__ == "__main__":
    check(len(sys.argv) == 2 and sys.argv[1] in ("pilot", "run", "verify"))
    main(sys.argv[1])
