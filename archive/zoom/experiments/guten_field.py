"""Verify the solution on each book, retaining coordinates, clocks and no text."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS
from src.guten import Shelf
from src.guten_terms import STRIDES, Dictionary, solve
from src.native import extension
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import ROOT, catalog, inputs, require

ROUNDS = 3


def paths(idx):
    base = ROOT / f"{int(idx)}-peaks"
    return base.with_suffix(".npz"), base.with_suffix(".json")


def load(meta):
    f, path = paths(meta["book"])
    stamp = json.loads(path.read_bytes())
    row = stamp["book"]
    require(row["book"] == meta["book"] and row["split"] == meta["split"])
    require(row["input"] == meta["input"] and digest(f) == row["sha"])
    with np.load(f) as z:
        vals = {k: z[k] for k in z.files}
    shape = (int(meta["questions"]), row["parts"])
    require(
        set(vals)
        == {"bm25", "small", "word", "alone", "peak", "locus", "grid96", "grid16", "grid4"}
    )
    for k, x in vals.items():
        size = (
            (shape[0], int(meta["passages"]))
            if k in ("bm25", "grid96", "grid16", "grid4")
            else shape
        )
        require(x.shape == size and np.isfinite(x).all())
    require(len(stamp["runs"]) == len(STRIDES) * ROUNDS)
    return stamp, vals


def compare(shelf, active, seed=0):
    """Measure complete request lists, including returning and checking the shape in C++."""
    out, counts, times = {}, {}, []
    rng = np.random.default_rng(seed)
    for h in STRIDES:
        solve(active[0], h)
    for rep in range(ROUNDS):
        for h in rng.permutation(STRIDES).tolist():
            begin = clock()
            answer = [solve(args, h) for args in active]
            wall = clock() - begin
            times.append(dict(rep=rep, stride=h, seconds=wall))
            a, p, c = zip(*answer, strict=True)
            count = sum(c)
            z = (np.stack(a, axis=1), np.stack(p, axis=1))
            if rep == 0:
                out[h] = z
                counts[h] = count
            else:
                require(
                    count == counts[h]
                    and all(np.array_equal(w, u) for w, u in zip(z, out[h], strict=True))
                )
            del answer
    exact, where = out[1]
    require(counts[1] == shelf.n * len(active))
    require((where >= shelf.left).all() and (where < shelf.right).all())
    result = {}
    for h, (a, p) in out.items():
        mismatch = int((a[0] != exact[0]).sum())
        moved = int((p[0] != where[0]).sum())
        px = shelf.aggregate(a[0])
        base = shelf.aggregate(exact[0])
        delta = int((px.argmax(1) != base.argmax(1)).sum())
        if h == 0:
            require(np.array_equal(a, exact) and np.array_equal(p, where), "Check numerical bound")
            result.update(word=a[0], alone=a[1], peak=p[0], locus=p[1])
        elif h != 1:
            result["grid" + str(h)] = px
        require(np.all(a <= exact))
        for t in times:
            if t["stride"] == h:
                t.update(
                    samples=counts[h],
                    asked=a.shape[1],
                    parts=a[0].size,
                    different=mismatch,
                    moved=moved,
                    top=delta,
                    loss=float((exact[0] - a[0]).max()),
                    alt_value=int((a[1] != exact[1]).sum()),
                    alt_moved=int((p[1] != where[1]).sum()),
                )
    return result, times


def measure(book, idx):
    t = clock()
    shelf = Shelf.build(book.chunks)
    t0 = clock()
    d = Dictionary.build(shelf)
    t1 = clock()
    active = [d.inputs(q) for q in book.questions]
    t2 = clock()
    bm = [d.lexical(q, shelf) for q in book.questions]
    t3 = clock()
    vals, times = compare(shelf, active, 127423 + int(idx))
    vals["bm25"], vals["small"] = (np.stack(v) for v in zip(*bm, strict=True))
    info = dict(
        words=shelf.n,
        parts=len(shelf.left),
        asked=len(active),
        index_bytes=d.bytes,
        terms=len(d.postings),
        source_hits=sum(len(v) for v in d.postings.values()),
        qterms=sum(len(a[3]) for a in active),
        hits=sum(len(a[2]) for a in active),
        empty=sum(len(a[3]) == 0 for a in active),
        layout=t0 - t,
        dictionary=t1 - t0,
        prepare=t2 - t1,
        bm25=t3 - t2,
    )
    return vals, times, info


def main(trial=False):
    check_seals(
        "GUTEN-PLAN",
        "GUTEN-DATA",
        "GUTEN-READ",
        "GUTEN-ENCODER",
        "GUTEN-GEOMETRY",
        "GUTEN-FIELD",
        "GUTEN-CLOCK",
    )
    extension("guten")
    logs, costs = [], []
    require(trial or not (RESULTS / "guten_field.csv").exists())
    start = clock()
    for meta in catalog():
        i = meta["book"]
        f, receipt = paths(i)
        if trial or not receipt.exists():
            book = inputs(meta)
            t = clock()
            vals, times, info = measure(book, i)
            if trial:
                print(info)
                print([x for x in times if x["rep"] == 0 and x["stride"] in (0, 1)])
                return
            info = dict(
                book=i, split=meta["split"], input=meta["input"], **info, seconds=clock() - t
            )
            np.savez(f, **vals)
            info.update(sha=digest(f), bytes=f.stat().st_size)
            receipt.write_text(json.dumps(dict(book=info, runs=times)) + "\n")
            del vals, book
        stamp, data = load(meta)
        del data
        logs.append(stamp["book"])
        costs.extend(dict(book=i, split=meta["split"], **r) for r in stamp["runs"])
        print(
            meta["split"],
            i,
            len(logs),
            logs[-1]["parts"],
            logs[-1]["hits"],
            round(logs[-1]["seconds"], 3),
            round(clock() - start, 2),
            flush=True,
        )
    require(len(logs) == 100)
    write("guten_field", logs)
    write("guten_clock", costs)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["trial"]))
    main(len(sys.argv) > 1)
