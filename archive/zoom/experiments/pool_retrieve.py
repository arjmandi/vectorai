"""Grade exact lowercase phrase matches at a known cutoff, with an independent earlier report."""

import sys

import numpy as np

from src.data import OUT, RESULTS
from src.guten import check
from src.guten_price import interval, price_draws
from src.guten_rank import TOP
from src.pool import METHODS
from src.pool_rank import LISTS
from src.velocity_store import check_seals

from .common import write
from .guten_data import COUNTS, catalog
from .guten_retrieval import K
from .pool_lists import verify
from .radial_retrieve import FILE as OUTPUT
from .radial_retrieve import NAMES as OLD
from .radial_retrieve import numbers
from .reader_replay import records
from .veto_views import arrays, save

FILE = OUT / "pool-ranks-hits.npz"
RETAIN = (
    "bm25",
    "bm25max",
    "field",
    "dense",
    "densemax",
    "without",
    "fusion",
    "all",
    "near",
    "flat",
    "wave",
)
NAMES = LISTS + RETAIN
BASE = (
    *METHODS,
    *(k + ".without" for k in METHODS),
    "bm25",
    "field",
    "fusion",
    "all",
    "near",
    "flat",
    "wave",
)
SEED = 201237


def grade():
    from .guten_enroll import targets
    from .guten_marks import labels, matching

    check_seals(
        "POOL-PLAN",
        "POOL-LISTS",
        "RADIAL-RANKS-HITS",
        "POOL-RETRIEVAL-CODE",
        "GUTEN-OBSERVATIONS",
        "GUTEN-MATCH",
    )
    new = verify()
    old = arrays(OUTPUT)
    check(np.array_equal(new["book"], old["book"]) and tuple(old["names"]) == OLD)
    rank = new["ranks"]
    check(rank.shape == (100, 30, len(LISTS), TOP))

    def joined(items, name):
        return np.concatenate(
            [np.stack(items), old[name][:, :, [OLD.index(t) for t in RETAIN]]], axis=2
        )

    answers = []
    sources = []
    costs = []
    spot = []
    parent = []
    available = []
    b = 0
    for part in COUNTS:
        ref = labels(part)
        for m in catalog(part):
            shelf, marks, task = targets(m, ref)
            check(int(m["book"]) == new["book"][b])
            matched = np.zeros((30, len(shelf.chunks)), bool)
            source = np.zeros_like(matched)
            for i, t in enumerate(marks):
                matched[i, matching(shelf.chunks, t)] = True
                if 0 <= t.original < len(shelf.chunks):
                    source[i, t.original] = True
            answers.append(numbers(rank[b], matched))
            sources.append(numbers(rank[b], source))
            costs.append(np.diff(shelf.ptr)[rank[b]].cumsum(-1, dtype="i4"))
            ids = new["ids"][b].reshape(30, -1)
            data = dict(left=shelf.left[ids], right=shelf.right[ids], parent=shelf.parent[ids])
            active, _, _ = task.events(data, shelf.left[ids])
            spot.append(active.reshape(30, len(METHODS), 32))
            parent.append(task.parent_hit(data["parent"]).reshape(30, len(METHODS), 32))
            available.append(matched.any(1))
            b += 1
        print("graded", part, b, flush=True)
    save(
        False,
        FILE,
        dict(
            book=new["book"],
            names=np.array(NAMES),
            hit=joined(answers, "hit"),
            source=joined(sources, "source"),
            words=joined(costs, "words"),
            active=np.stack(spot),
            parent=np.stack(parent),
            available=np.stack(available),
        ),
    )


def report():
    check_seals("POOL-RETRIEVAL-CODE", "POOL-RANKS-HITS", "RADIAL-RETRIEVAL")
    data = arrays(FILE)
    spine = catalog()
    check(
        tuple(data["names"]) == NAMES and data["book"].tolist() == [int(m["book"]) for m in spine]
    )
    x = data["hit"]
    y = data["source"]
    w = data["words"]
    a = data["active"]
    p = data["parent"]
    check(x.shape == y.shape == (len(spine), 30, len(NAMES)) and w.shape == (*x.shape, TOP))
    check(a.shape == p.shape == (len(spine), 30, len(METHODS), 32) and (a <= p).all())
    check(
        ((1 <= x) & (x <= 21) & (1 <= y) & (y <= 21)).all()
        and (np.diff(w, axis=3) > 0).all()
        and (w > 0).all()
    )
    check(((x <= 20) <= data["available"][:, :, None]).all() and data["available"].sum() == 2474)
    baseline = {(r["split"], r["method"], int(r["k"])): r for r in records("radial_retrieval")}
    logs = []
    effects = []
    pools = []
    for part in (*COUNTS, "all"):
        mask = np.array([part == "all" or m["split"] == part for m in spine])
        n = int(mask.sum()) * 30
        for j, k in enumerate(NAMES):
            for d in K:
                yes = x[mask, :, j] <= d
                origin = y[mask, :, j] <= d
                row = dict(
                    split=part,
                    method=k,
                    k=d,
                    n=n,
                    hits=int(yes.sum()),
                    recall=yes.mean(),
                    source=int(origin.sum()),
                    words=w[mask, :, j, d - 1].mean(),
                )
                if k in RETAIN:
                    prev = baseline[part, k, d]
                    check(
                        int(prev["hits"]) == row["hits"]
                        and abs(float(prev["words"]) - row["words"]) < 1e-8
                    )
                    check(int(prev["source"]) == row["source"])
                logs.append(row)
        for j, k in enumerate(METHODS):
            for h in (1, 2, 4, 8, 16, 32):
                pools.append(
                    dict(
                        split=part,
                        method=k,
                        k=h,
                        n=n,
                        available=int(data["available"][mask].sum()),
                        parent=int(p[mask, :, j, :h].any(-1).sum()),
                        core=int(a[mask, :, j, :h].any(-1).sum()),
                    )
                )
        if part not in ("test", "all"):
            continue
        rng = price_draws(SEED, 10000, int(mask.sum()))
        for d in K:
            val = x[mask] <= d
            sample = rng @ (val.sum(1).astype("d") * (100 / n))
            for k in METHODS:
                j = NAMES.index(k)
                for other in BASE:
                    if k == other:
                        continue
                    u = NAMES.index(other)
                    b, low, h = interval(sample[:, j] - sample[:, u])
                    changed = val[:, :, j] != val[:, :, u]
                    effects.append(
                        dict(
                            split=part,
                            method=k,
                            control=other,
                            k=d,
                            n=n,
                            gained=int((changed & val[:, :, j]).sum()),
                            lost=int((changed & val[:, :, u]).sum()),
                            points=b,
                            low=low,
                            high=h,
                        )
                    )
    return dict(retrieval=logs, differences=effects, coverage=pools)


def main(op):
    if op == "grade":
        grade()
        return
    if op == "verify":
        check_seals("POOL-RETRIEVAL")
    for suffix, rows in report().items():
        name = "pool_" + suffix
        if op == "export":
            check(not (RESULTS / (name + ".csv")).exists())
            write(name, rows)
        old = records(name)
        check(len(rows) == len(old))
        for r, v in zip(rows, old, strict=True):
            check(set(r) == set(v))
            for k, x in r.items():
                if isinstance(x, (float, np.floating)):
                    check(abs(float(v[k]) - x) < 1e-9)
                else:
                    check(str(x) == v[k])
        print("verified", name, len(rows))


if __name__ == "__main__":
    check(sys.argv[1:] in (["grade"], ["export"], ["verify"]))
    main(sys.argv[1])
