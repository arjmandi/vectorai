"""Build the six lists with the corresponding question vectors. No marked inputs."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.guten import Shelf, check
from src.guten_rank import CANDIDATES, TOP
from src.guten_terms import Dictionary
from src.native import extension
from src.pool import METHODS, WRITERS
from src.pool_rank import LISTS, combine, lexical, panels
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import catalog, inputs
from .pool_data import HOME
from .pool_write import restore
from .reader_replay import records

OUTFILE = OUT / "pool-ranks.npz"


def make(m, receipts):
    t = clock()
    book = inputs(m)
    shelf = Shelf.build(book.chunks)
    u = clock()
    d = Dictionary.build(shelf)
    v = clock()
    books = {k: restore(m, receipts[m["book"], k]) for k in WRITERS}
    t0 = clock()
    terms = lexical(shelf, d, book.questions)
    t1 = clock()
    plans, ranks = panels(shelf, terms, books)
    row, idx, reverse = combine(plans)
    t2 = clock()
    n = np.bincount(row, minlength=len(book.questions))
    check((n >= CANDIDATES).all() and (n <= len(METHODS) * CANDIDATES).all())
    check((idx < len(shelf.lo)).all() and int(shelf.n) == int(m["words"]))
    meta = dict(
        book=m["book"],
        split=m["split"],
        input=m["input"],
        micro=receipts[m["book"], "micro"]["sha"],
        bekko=receipts[m["book"], "bekko"]["sha"],
        layout=u - t,
        dictionary=v - u,
        load=t0 - v,
        lexical=t1 - t0,
        ranking=t2 - t1,
        pairs=len(row),
        cells=len(shelf.lo) * len(book.questions),
        least=int(n.min()),
        most=int(n.max()),
    )
    arrays = dict(ranks=ranks, row=row, idx=idx, reverse=reverse)
    for k in METHODS:
        arrays.update({k + "_" + s: a for s, a in plans[k].items()})
    return meta, arrays


def paths(m):
    p = HOME / (m["book"] + "-lists.npz")
    return p, p.with_suffix(".json")


def load(m, expected=None):
    f, g = paths(m)
    row = json.loads(g.read_bytes())
    check(row["book"] == m["book"] and row["input"] == m["input"] and row["split"] == m["split"])
    check(row["size"] == f.stat().st_size and row["sha"] == digest(f))
    if expected is not None:
        check(expected["sha"] == row["sha"] and expected["book"] == row["book"])
    with np.load(f, allow_pickle=False) as handle:
        raw = dict(handle)
    plans = {
        k: {s[len(k) + 1 :]: v for s, v in raw.items() if s.startswith(k + "_")} for k in METHODS
    }
    q, i, j = combine(plans)
    check(
        np.array_equal(q, raw["row"])
        and np.array_equal(i, raw["idx"])
        and np.array_equal(j, raw["reverse"])
    )
    check(len(q) == row["pairs"] and raw["ranks"].shape == (30, len(LISTS), TOP))
    check((raw["ranks"] >= 0).all() and (raw["ranks"] < int(m["passages"])).all())
    check((np.diff(np.sort(raw["ranks"], axis=2), axis=2) > 0).all())
    for k, a in plans.items():
        check(np.array_equal(raw["ranks"][:, LISTS.index(k)], a["full"]))
        check(all(np.isfinite(v).all() for v in a.values()))
        check(not any("reply" in v for v in a) and "local_dense" in a)
    return row, raw["ranks"], plans, (q, i, j)


def verify():
    check_seals("POOL-LISTS", "POOL-CORE", "POOL-LISTS-CODE", "POOL-WRITE")
    receipts = {(r["book"], r["model"]): r["sha"] for r in records("pool_write")}
    with np.load(OUTFILE, allow_pickle=False) as f:
        data = dict(f)
    meta = catalog()
    stats = records("pool_lists")
    check(tuple(data["lists"]) == LISTS and tuple(data["names"]) == METHODS)
    check(data["ranks"].shape == (100, 30, len(LISTS), TOP))
    check(data["ids"].shape == (100, 30, len(METHODS), CANDIDATES))
    check((np.diff(np.sort(data["ids"], axis=3), axis=3) > 0).all() and (data["ids"] >= 0).all())
    check((np.diff(np.sort(data["ranks"], axis=3), axis=3) > 0).all())
    for i, (m, r) in enumerate(zip(meta, stats, strict=True)):
        check(m["book"] == r["book"] == str(data["book"][i]) and m["input"] == r["input"])
        check(all(r[k] == receipts[m["book"], k] for k in WRITERS))
        check(data["ranks"][i].min() >= 0 and data["ranks"][i].max() < int(m["passages"]))
        check(data["ids"][i].max() < int(r["cells"]) // 30)
        counts = [len(np.unique(z)) for z in data["ids"][i]]
        check(
            sum(counts) == int(r["pairs"])
            and min(counts) == int(r["least"])
            and max(counts) == int(r["most"])
        )
        for j, k in enumerate(METHODS):
            check(
                np.array_equal(
                    data["parent"][i, :, j],
                    data["source"][data["offset"][i] + data["ids"][i, :, j]],
                )
            )
            check(int(data["offset"][i + 1] - data["offset"][i]) == int(r["cells"]) // 30)
            for x, y in zip(
                data["ranks"][i, :, LISTS.index(k)], data["parent"][i, :, j], strict=True
            ):
                check(set(x) <= set(y))
    print("verified", len(stats), sum(int(r["pairs"]) for r in stats))
    return data


def main(pilot):
    check_seals(
        "POOL-PLAN",
        "POOL-CORE",
        "POOL-LISTS-CODE",
        "GUTEN-DATA",
        "GUTEN-ENCODER",
        "GUTEN-RANKER",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    extension("guten")
    check_seals("POOL-WRITE", "POOL-WRITE-CODE")
    receipts = {(r["book"], r["model"]): r for r in records("pool_write")}
    if pilot:
        info, _ = make(catalog("train")[0], receipts)
        print(info)
        return
    check(not (OUTFILE.exists() or (RESULTS / "pool_lists.csv").exists()))
    rows, ranks, idx, pa, parents = [], [], [], [], []
    for m in catalog():
        f, g = paths(m)
        if not g.exists():
            info, tables = make(m, receipts)
            tmp = f.with_suffix(".part")
            with tmp.open("xb") as h:
                np.savez_compressed(h, **tables)
            tmp.replace(f)
            info.update(sha=digest(f), size=f.stat().st_size)
            with g.open("x") as h:
                json.dump(info, h)
            del tables
        log, x, plans, _ = load(m)
        rows.append(log)
        ranks.append(x)
        idx.append(np.stack([v["ids"] for v in plans.values()], axis=1))
        pa.append(np.stack([v["parent"] for v in plans.values()], axis=1))
        source = Shelf.build(inputs(m).chunks).parent
        check(np.array_equal(source[idx[-1]], pa[-1]))
        parents.append(source)
        print(
            len(rows),
            m["book"],
            log["pairs"],
            log["cells"],
            round(log["ranking"], 4),
            flush=True,
        )
    check(len(rows) == 100)
    with OUTFILE.open("xb") as h:
        np.savez_compressed(
            h,
            names=METHODS,
            lists=LISTS,
            book=np.array([v["book"] for v in rows], "i4"),
            ids=np.stack(idx),
            ranks=np.stack(ranks),
            parent=np.stack(pa),
            source=np.concatenate(parents),
            offset=np.cumsum([0, *map(len, parents)]).astype("i4"),
        )
    write("pool_lists", rows)
    print("total", *[sum(row[k] for row in rows) for k in ("pairs", "cells", "lexical", "ranking")])


if __name__ == "__main__":
    check(sys.argv[1:] in (["pilot"], ["run"], ["verify"]))
    if sys.argv[1] == "verify":
        verify()
    else:
        main(sys.argv[1] == "pilot")
