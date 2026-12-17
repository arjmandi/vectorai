"""Source and question only. Verify the dual calculation, token positions and field peaks."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.guten import Shelf, check
from src.guten_rank import CANDIDATES, TOP, order
from src.guten_terms import Dictionary
from src.native import extension
from src.radial import FLAT, HASH, PIN, RADII, WAVE, Memory, normalize, query
from src.radial_rank import LISTS, METHODS, combine, panels
from src.radial_rank import inputs as lexical
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import catalog, inputs
from .radial_data import HOME, fetch
from .reader_replay import records

OUTFILE = OUT / "radial-ranks.npz"


def inspect(shelf, mem, model, q, score, place):
    """Use one full core in each quarter of every book. No native filter is used below."""
    count, moves, bad = 0, 0, 0
    worst = 0.0
    words = mem.words
    for i in np.linspace(0, len(shelf.lo) - 1, 4, dtype=int):
        beg = shelf.left[i]
        end = shelf.right[i]
        j = shelf.parent[i]
        u, v = shelf.ptr[j : j + 2]
        ids = words.types[words.ids[words.ptr[u] : words.ptr[v]]]
        addr = np.repeat(np.arange(u, v), np.diff(words.ptr[u : v + 1]))
        check(len(ids) == len(addr))
        dist = np.abs(np.arange(beg, end)[:, None] - addr)
        for k, r in enumerate(RADII):
            for name, weights in (
                (FLAT[k], (dist <= r).astype("d")),
                (WAVE[k], mem.rho[k] ** dist),
            ):
                direct = normalize(weights @ model.weights[ids])
                maps = q @ direct.T
                val = maps.max(1)
                loc = place[name][:, i] - beg
                delta = np.abs(score[name][:, i] - val)
                alt = np.abs(maps[np.arange(len(q)), loc] - val)
                worst = max(worst, float(delta.max()), float(alt.max()))
                count += len(q)
                moves += int((loc != maps.argmax(1)).sum())
                bad += int((alt > 1e-10).sum())
    check(count == 4 * 6 * len(q) and worst < 1e-10 and not bad)
    return dict(checks=count, ties=moves, bad=bad, error=worst)


def make(m, model):
    t = clock()
    book = inputs(m)
    shelf = Shelf.build(book.chunks)
    z = clock()
    d = Dictionary.build(shelf)
    u = clock()
    mem, log = Memory.make(model, shelf)
    start = clock()
    q, info = model.questions(book.questions)
    t1 = clock()
    direct = mem.score(shelf, q)
    t2 = clock()
    dots = query(model, mem.words, q)
    t3 = clock()
    projected = mem.project(shelf, dots)
    t4 = clock()
    score, place = mem.fields(shelf, dots)
    t5 = clock()
    x, y = lexical(shelf, d, book.questions)
    score.update(x)
    score.update(direct)
    place.update(y)
    t6 = clock()
    plans, ranks = panels(shelf, score, place)
    row, idx, reverse = combine(plans)
    t7 = clock()
    costs = {}
    for k in direct:
        error = float(np.max(np.abs(direct[k] - projected[k])))
        changes = order(projected[k]) != order(direct[k])
        costs.update(
            {
                k + "_error": error,
                k + "_ranks": int(changes.sum()),
                k + "_first": int(changes[:, 0].sum()),
            }
        )
        check(error < 1e-10)
    read = mem.words.audit(model, shelf)
    examined = inspect(shelf, mem, model, q, score, place)
    check(int(shelf.n) == int(m["words"]) and (idx >= 0).all() and (idx < len(shelf.lo)).all())
    issued = np.bincount(row, minlength=len(book.questions))
    check((issued >= CANDIDATES).all() and (issued <= len(METHODS) * CANDIDATES).all())
    meta = dict(
        book=m["book"],
        split=m["split"],
        input=m["input"],
        layout=z - t,
        dictionary=u - z,
        tokens=shelf.n,
        types=len(mem.words.types),
        checked=read,
        **log,
        encoding=t1 - start,
        question_tokens=info["pieces"],
        matrix=t2 - t1,
        dots=t3 - t2,
        regions_project=t4 - t3,
        spatial=t5 - t4,
        lexical=t6 - t5,
        ranking=t7 - t6,
        verification=clock() - t7,
        **costs,
        **examined,
        pairs=len(idx),
        cells=len(q) * len(shelf.left),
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
    check_seals("RADIAL-LISTS", "RADIAL-CORE", "RADIAL-LISTS-CODE")
    with np.load(OUTFILE, allow_pickle=False) as f:
        data = dict(f)
    meta = catalog()
    stats = records("radial_lists")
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
        "RADIAL-PLAN",
        "RADIAL-CORE",
        "RADIAL-LISTS-CODE",
        "GUTEN-DATA",
        "GUTEN-ENCODER",
        "GUTEN-RANKER",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    extension("radial")
    extension("guten")
    start = clock()
    model = fetch()
    loaded = clock() - start
    print("model", loaded, flush=True)
    if pilot:
        info, _ = make(catalog("train")[0], model)
        print(info)
        return
    check(not (OUTFILE.exists() or (RESULTS / "radial_lists.csv").exists()))
    rows, ranks, idx, pa, parents = [], [], [], [], []
    for m in catalog():
        f, g = paths(m)
        if not g.exists():
            info, tables = make(m, model)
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
            log["checks"],
            log["types"],
            round(log["write"], 4),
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
    write("radial_lists", rows)
    write(
        "radial_device",
        [
            dict(
                pin=PIN,
                model=HASH["model.safetensors"],
                tokenizer=HASH["tokenizer.json"],
                load=loaded,
            )
        ],
    )
    print(
        "total",
        *[
            sum(row[k] for row in rows)
            for k in ("pairs", "checks", "cells", "write", "fields", "spatial")
        ],
    )


if __name__ == "__main__":
    check(sys.argv[1:] in (["pilot"], ["run"], ["verify"]))
    if sys.argv[1] == "verify":
        verify()
    else:
        main(sys.argv[1] == "pilot")
