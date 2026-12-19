"""Unmarked rankings and exact dense comparisons for every released book."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.guten import Shelf, check
from src.guten_rank import CANDIDATES, TOP
from src.guten_terms import Dictionary
from src.native import extension
from src.sparse_rank import BOX, LISTS, METHODS, PRODUCT, combine, fields, panels
from src.sparse_rank import inputs as surface
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import catalog, inputs
from .reader_replay import records
from .sparse_write import HOME

OUTFILE = OUT / "sparse-ranks.npz"


def points(shelf, terms, quick, block):
    t = clock()
    a, b, c = fields(shelf, terms, True, True, not quick)
    dt = clock() - t
    check((c <= shelf.n).all())
    if not quick:
        check((c == shelf.n).all())
    else:
        check(np.array_equal(c, block.count))
    for k in PRODUCT + BOX:
        check(np.array_equal(a[k], block.score[k]), k)
        check(np.array_equal(b[k], block.place[k]), k)
    return dt


def make(m):
    t = clock()
    book = inputs(m)
    shelf = Shelf.build(book.chunks)
    z = clock()
    dictionary = Dictionary.build(shelf)
    u = clock()
    block = surface(shelf, dictionary, book.questions)
    v = clock()
    plans, ranks = panels(shelf, block)
    r = clock()
    row, idx, reverse = combine(plans)
    pairs = len(idx)
    check(int(shelf.n) == int(m["words"]) and (idx >= 0).all() and (idx < len(shelf.lo)).all())
    issued = np.bincount(row, minlength=len(book.questions))
    check((issued >= CANDIDATES).all() and (issued <= len(METHODS) * CANDIDATES).all())
    terms = [dictionary.inputs(q) for q in book.questions]
    # Alternate dense first and sparse first across the preassigned input order.
    logs = {}
    order = catalog().index(m) % 2
    for name in ("fast", "scan") if order == 0 else ("scan", "fast"):
        logs[name] = points(shelf, terms, name == "fast", block)
    hits = sum(len(a[2]) for a in terms)
    cells = block.score["small"].size
    cost = block.count.sum(0)
    check(cost[0] <= 2 * cells + hits and (cost[1:] <= cells + 2 * hits).all())
    meta = dict(
        book=m["book"],
        split=m["split"],
        input=m["input"],
        layout=z - t,
        dictionary=u - z,
        fields=v - u,
        rank=r - v,
        words=shelf.n,
        terms=len(dictionary.postings),
        questions=len(issued),
        posts=hits,
        cells=cells,
        dense=len(issued) * shelf.n,
        product=int(cost[0]),
        flat12=int(cost[1]),
        flat40=int(cost[2]),
        flat120=int(cost[3]),
        first=order,
        fast=logs["fast"],
        scan=logs["scan"],
        scores=6 * cells,
        pairs=pairs,
        least=int(issued.min()),
        most=int(issued.max()),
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
        check(not any("reply" in v or "dense" in v for v in a))
    return row, raw["ranks"], plans, (q, i, j)


def verify():
    check_seals("SPARSE-LISTS", "SPARSE-CORE", "SPARSE-LISTS-CODE")
    with np.load(OUTFILE, allow_pickle=False) as f:
        data = dict(f)
    meta = catalog()
    stats = records("sparse_lists")
    check(tuple(data["lists"]) == LISTS and tuple(data["names"]) == METHODS)
    check(data["ranks"].shape == (100, 30, len(LISTS), TOP))
    check(data["ids"].shape == (100, 30, len(METHODS), CANDIDATES))
    check((np.diff(np.sort(data["ids"], axis=3), axis=3) > 0).all() and (data["ids"] >= 0).all())
    check((np.diff(np.sort(data["ranks"], axis=3), axis=3) > 0).all())
    for i, (m, r) in enumerate(zip(meta, stats, strict=True)):
        check(m["book"] == r["book"] == str(data["book"][i]) and m["input"] == r["input"])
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
        "SPARSE-PLAN",
        "SPARSE-CORE",
        "SPARSE-LISTS-CODE",
        "GUTEN-DATA",
        "GUTEN-ENCODER",
        "GUTEN-RANKER",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    extension("sparse")
    extension("guten")
    if pilot:
        info, _ = make(catalog("train")[0])
        print(info)
        return
    check(not (OUTFILE.exists() or (RESULTS / "sparse_lists.csv").exists()))
    rows, ranks, idx, pa, parents = [], [], [], [], []
    for m in catalog():
        f, g = paths(m)
        if not g.exists():
            info, tables = make(m)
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
            log["product"],
            log["dense"],
            round(log["scan"], 4),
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
    write("sparse_lists", rows)
    print(
        "total",
        *[sum(row[k] for row in rows) for k in ("pairs", "product", "dense", "fast", "scan")],
    )


if __name__ == "__main__":
    check(sys.argv[1:] in (["pilot"], ["run"], ["verify"]))
    if sys.argv[1] == "verify":
        verify()
    else:
        main(sys.argv[1] == "pilot")
