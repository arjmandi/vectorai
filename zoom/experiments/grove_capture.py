"""Build the direction field once, query it on the frozen lists and verify all prices."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import CACHE, RESULTS
from src.fable_encoder import unit
from src.grove import CELLS, DIM, MODEL, SOURCE, encode_query, normalized, write_book
from src.grove_code import BYTES, DEPTH, certificate, decode, encode
from src.grove_profile import PLANES, RAW, STORED, audit, profile
from src.guten import Shelf, check
from src.pool import memory
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import catalog, inputs
from .pool_data import fetch
from .pool_lists import load as candidates
from .pool_write import restore
from .reader_replay import records
from .veto_views import arrays, save

HOME = CACHE / "grove"


def paths(m):
    f = HOME / (m["book"] + "-field.npz")
    return f, f.with_suffix(".json")


def load(m, expected=None):
    f, g = paths(m)
    info = json.loads(g.read_bytes())
    a = info["item"]
    check(a["input"] == m["input"] and a["book"] == m["book"] and a["split"] == m["split"])
    check(a["sha"] == digest(f) and int(a["size"]) == f.stat().st_size)
    if expected is not None:
        check(expected == {k: str(v) for k, v in a.items()})
    z = arrays(f)
    check(tuple(z) == STORED and len(info["methods"]) == len(STORED))
    for k in STORED:
        check(z[k].shape == (30, 32, 5, RAW.get(k, CELLS)))
        audit(z[k], RAW.get(k, CELLS))
    return info, z


def validate(m, source, engine):
    book = inputs(m)
    shelf = Shelf.build(book.chunks)
    base, cells, item = write_book(engine, shelf)
    req, log = encode_query(engine, book.questions)
    old = restore(m, source)
    verify = {
        "book": m["book"],
        "input": m["input"],
        "split": m["split"],
        "original": source["sha"],
    }
    for k, x in memory(old, "late").items():
        check(np.array_equal(x, base[k]), k)
    check(np.array_equal(req.pooled, old["question"]))
    for s in ("chunks", "padded", "pieces", "batches"):
        check(item[s] == int(source["passage_" + s]))
    for s in ("pieces", "padded"):
        check(log[s] == int(source["question_" + s]))
    n = len(shelf.left)
    info = {**verify, "regions": n, "base": sum(x.nbytes for x in base.values()), **item}
    info.update({"query_" + k: v for k, v in log.items()})
    anchor = base["child"]
    check(cells.shape == (n, CELLS, DIM) and n == int(source["child_count"]))
    # The compact book memory is produced before looking at any shortlist.
    bank = {}
    bills = {}
    for k, r in RAW.items():
        t = clock()
        bank[k], missing = normalized(cells, anchor, r)
        bills[k] = dict(
            book=m["book"],
            mode=k,
            resolution=r,
            depth=0,
            bytes=bank[k].nbytes,
            empty=missing,
            prepare=clock() - t,
        )
    target = bank["eight"]
    del cells
    zero = np.zeros_like(anchor)
    start = clock()
    sign = encode(target, zero, 1)
    elapsed = clock() - start
    # In addition to timing all planes, time the actual one-plane book separately.
    t = clock()
    one = encode(target, anchor, 1)
    fast = clock() - t
    t = clock()
    code = encode(target, anchor, DEPTH)
    prepare = clock() - t
    check(
        np.array_equal(one.signs, code.signs[:, :, :1])
        and np.array_equal(one.scale, code.scale[:, :, :1])
    )
    check(np.array_equal(one.bound, code.bound[:, :, :2]))
    info.update(
        bounds=code.bound.nbytes, all_planes=prepare, first_plane=fast, direct_plane=elapsed
    )
    for k, d in PLANES.items():
        amount = code.bytes(d)
        check(amount == n * CELLS * d * BYTES)
        bills[k] = dict(
            book=m["book"],
            mode=k,
            resolution=CELLS,
            depth=d,
            bytes=amount,
            empty=bills["eight"]["empty"],
            prepare=(elapsed if k == "sign" else fast if d == 1 else prepare),
        )
    first, _, plans, _ = candidates(m)
    info.update(lists=first["sha"])
    ix = plans[SOURCE]["ids"]
    fields = {}
    for k in STORED:
        t = clock()
        if k in RAW:
            x = bank[k][ix]
        elif k == "sign":
            x = decode(sign.subset(ix), zero[ix], 1)
        else:
            x = decode(code.subset(ix), anchor[ix], PLANES[k])
        u = clock()
        fields[k] = profile(x, req)
        bills[k].update(decode=u - t, profile=clock() - u)
    checked = []
    for group, base, planes in (("relative", anchor, code), ("zero", zero, sign)):
        proof = certificate(target[ix], base[ix], unit(req.pooled).astype("d"), planes.subset(ix))
        check(proof[0]["cores"] == 30 * 32 and all(r["cells"] == 30 * 32 * CELLS for r in proof))
        for row in proof:
            checked.append(dict(book=m["book"], kind=group, **row))
    return dict(item=info, methods=list(bills.values()), proof=checked), fields


def record(m, source, engine):
    f, g = paths(m)
    if not g.exists():
        r, x = validate(m, source, engine)
        stage = f.with_suffix(".stage")
        save(False, stage, x)
        stage.replace(f)
        r["item"].update(sha=digest(f), size=f.stat().st_size)
        with g.open("x") as h:
            json.dump(r, h)
    log, _ = load(m)
    check(log["item"]["original"] == source["sha"])
    return log


def main(pilot):
    import mlx.core as mx

    from src.pool_engine import Engine

    check_seals(
        "GROVE-PLAN",
        "GROVE-CORE",
        "GROVE-CAPTURE-CODE",
        "POOL-CORE",
        "POOL-PARITY",
        "POOL-WRITE-CODE",
        "POOL-WRITE",
        "POOL-LISTS-CODE",
        "POOL-LISTS",
        "GUTEN-DATA",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    tag = "grove_pilot" if pilot else "grove_capture"
    check(not (RESULTS / (tag + ".csv")).exists())
    source = {r["book"]: r for r in records("pool_write") if r["model"] == MODEL}
    start = clock()
    engine = Engine(MODEL, fetch(MODEL))
    mx.synchronize()
    setup = clock() - start
    first = catalog("train")[0]
    t = clock()
    warm, _ = validate(first, source[first["book"]], engine)
    device = dict(
        model=MODEL, setup=setup, warm=clock() - t, weights=source[first["book"]]["weights"]
    )
    print("prepared", device, flush=True)
    if pilot:
        blocks = [warm]
    else:
        check_seals("GROVE-PILOT")
        blocks = []
        for m in catalog():
            j = record(m, source[m["book"]], engine)
            blocks.append(j)
            item = j["item"]
            print(
                len(blocks),
                item["book"],
                item["split"],
                item["regions"],
                round(item["seconds"], 3),
                item["size"],
                round(clock() - start, 1),
                flush=True,
            )
    write(tag, [b["item"] for b in blocks])
    write(tag + "_device", [device])
    for key in ("methods", "proof"):
        write(tag + "_" + key, [r for b in blocks for r in b[key]])
    print(
        "total", len(blocks), sum(b["item"]["regions"] for b in blocks), round(clock() - start, 1)
    )


if __name__ == "__main__":
    check(sys.argv[1:] in (["pilot"], ["run"]))
    main(sys.argv[1] == "pilot")
