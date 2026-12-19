"""Grade exact lowercase phrase matches at a known cutoff, with an independent earlier report."""

import sys

import numpy as np

from src.data import OUT, RESULTS
from src.guten import check
from src.guten_price import interval, price_draws
from src.guten_rank import TOP
from src.sparse_rank import LISTS, METHODS
from src.velocity_store import check_seals

from .common import write
from .guten_capture import METHODS as OLD
from .guten_capture import OUTPUT
from .guten_data import COUNTS, catalog
from .guten_retrieval import K
from .reader_replay import records
from .sparse_lists import verify
from .veto_views import arrays, save

FILE = OUT / "sparse-ranks-hits.npz"
RETAIN = ("dense", "densemax", "without", "fusion", "all", "cheap", "without_reader")
NAMES = LISTS + RETAIN
EARLY = {"bm25": "bm25", "small": "bm25max", "field": "field", **{k: k for k in RETAIN}}
BASE = ("bm25", "field", "bag", "box", "product", "pair", "fusion", "all")
SEED = 201232


def numbers(rank, success):
    check(
        rank.shape[0] == success.shape[0]
        and success.dtype == bool
        and rank.ndim == 3
        and rank.shape[2] == TOP
    )
    x = success[np.arange(len(rank))[:, None, None], rank]
    return np.where(x, np.arange(1, TOP + 1), TOP + 1).min(-1).astype("i1")


def grade():
    from .guten_enroll import targets
    from .guten_marks import labels, matching

    check_seals(
        "SPARSE-PLAN",
        "SPARSE-OBSERVATIONS",
        "SPARSE-RETRIEVAL-CODE",
        "GUTEN-OBSERVATIONS",
        "GUTEN-MATCH",
    )
    new = verify()
    old = arrays(OUTPUT)
    check(np.array_equal(new["book"], old["order"]) and tuple(old["methods"]) == OLD)
    for k, j in EARLY.items():
        if k not in RETAIN:
            check(
                np.array_equal(
                    new["ranks"][:, :, LISTS.index(k)], old["ranks"][:, :, OLD.index(j)]
                ),
                k,
            )
    rank = np.concatenate(
        (new["ranks"], old["ranks"][:, :, [OLD.index(v) for v in RETAIN]]), axis=2
    )
    check(rank.shape == (100, 30, len(NAMES), TOP))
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
            hit=np.stack(answers),
            source=np.stack(sources),
            words=np.stack(costs),
            active=np.stack(spot),
            parent=np.stack(parent),
            available=np.stack(available),
        ),
    )


def report():
    check_seals("SPARSE-RETRIEVAL-CODE", "SPARSE-RANKS-HITS", "GUTEN-OBSERVATIONS")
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
    baseline = {(r["split"], r["method"], int(r["k"])): r for r in records("guten_retrieval")}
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
                if k in EARLY:
                    prev = baseline[part, EARLY[k], d]
                    check(
                        int(prev["hits"]) == row["hits"]
                        and abs(float(prev["words"]) - row["words"]) < 1e-8
                    )
                    check(abs(float(prev["original"]) - origin.mean()) < 1.0e-10)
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
        check_seals("SPARSE-RETRIEVAL")
    for suffix, rows in report().items():
        name = "sparse_" + suffix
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
