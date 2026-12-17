"""First lowercase substring hit, with independent checks of lengths and generating passages."""

import csv
import gzip
import io
import sys
from itertools import product

import numpy as np

from src.data import RESULTS
from src.guten_rank import TOP
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_capture import METHODS, OUTPUT, verify_ranks
from .guten_data import COUNTS, catalog, inputs, require
from .guten_marks import attach, labels, matching
from .reader_replay import compare, records

K = (1, 2, 5, 10, 20)
TARGETS = ("hits", "original", "discount", "penalty", "weighted", "words")
LOG = RESULTS / "guten_retrieval_books.csv.gz"
NAMES = ("guten_retrieval", "guten_differences")


def evaluate(book, marks, ranks):
    verify_ranks(ranks, len(book.chunks), len(book.questions))
    require(len(marks) == len(book.questions) > 0)
    lengths = np.array([len(t.split()) for t in book.chunks])
    n, m, d = ranks.shape
    x = np.arange(d) + 1
    match = np.zeros((n, len(book.chunks)), bool)
    source = np.array([r.original for r in marks])
    for j, row in enumerate(marks):
        match[j, matching(book.chunks, row)] = True
    hits = np.take_along_axis(match[:, None, :], ranks, axis=2)
    rank = np.where(hits, x, d + 1).min(-1)
    original = np.where(ranks == source[:, None, None], x, d + 1).min(-1)
    w = lengths[ranks]
    total = w.cumsum(-1)
    first = np.take_along_axis(w, np.minimum(d - 1, rank - 1)[:, :, None], axis=-1).squeeze(-1)
    req = np.array([r.length for r in marks])
    penalty = np.minimum(1, req[:, None] / first)
    discount = 1 / np.log2(1 + rank)
    out = []
    for j, k in product(range(m), K):
        ok = rank[:, j] <= k
        out.append(
            dict(
                method=METHODS[j],
                k=k,
                n=n,
                hits=int(ok.sum()),
                original=int((original[:, j] <= k).sum()),
                discount=float(discount[ok, j].sum()),
                penalty=float(penalty[ok, j].sum()),
                weighted=float((penalty[ok, j] * discount[ok, j]).sum()),
                words=int(total[:, j, k - 1].sum()),
            )
        )
    valid = (source >= 0) & (source < match.shape[1])
    counts = match.sum(1)
    audit = dict(
        asked=n,
        empty=int((req == 0).sum()),
        absent=int((counts == 0).sum()),
        repeated=int((counts > 1).sum()),
        invalid=int((~valid).sum()),
        annotated=int(match[np.nonzero(valid)[0], source[valid]].sum()),
        marked=int(counts.sum()),
        length=int(req.sum()),
        longest=int(req.max()),
    )
    return out, audit


def grade():
    # The zero-shot policies were committed before any fitting. Give them the
    # whole release only after the nested display test has been completed.
    check_seals("GUTEN-OBSERVATIONS", "GUTEN-MATCH", "GUTEN-RETRIEVAL", "GUTEN-TEST-REPORT")
    require(not LOG.exists() and not (RESULTS / "guten_targets.csv").exists())
    with np.load(OUTPUT) as z:
        require(tuple(z["methods"].tolist()) == METHODS)
        order, ranks = z["order"], z["ranks"]
    require(ranks.shape == (100, 30, len(METHODS), TOP))
    require(order.tolist() == [int(r["book"]) for r in catalog()])
    require(digest(OUTPUT) == records("guten_device")[0]["rank_hash"])
    scores, audit = [], []
    for split in COUNTS:
        truth = labels(split)
        for meta in catalog(split):
            i = int(meta["book"])
            book = inputs(meta)
            j = order.tolist().index(i)
            data, stats = evaluate(book, attach(truth[i], book), ranks[j])
            scores.extend(dict(book=i, split=split, **r) for r in data)
            audit.append(dict(book=i, split=split, **stats))
    require(len(audit) == 100)
    write("guten_targets", audit)
    with (
        LOG.open("xb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as g,
        io.TextIOWrapper(g, newline="") as out,
    ):
        y = csv.DictWriter(out, fieldnames=scores[0].keys())
        y.writeheader()
        y.writerows(scores)
    print("books", len(audit), "scores", len(scores))


def summarize(spine, measure):
    lookup = {(r["book"], r["method"], int(r["k"])): r for r in measure}
    require(len(lookup) == len(measure) == len(spine) * len(METHODS) * len(K))
    rates = np.empty((len(spine), len(METHODS), len(K), len(TARGETS)))
    for i, meta in enumerate(spine):
        for j, k in product(range(len(METHODS)), range(len(K))):
            row = lookup[meta["book"], METHODS[j], K[k]]
            n = int(row["n"])
            require(n == 30 == int(meta["questions"]) and meta["split"] == row["split"])
            rates[i, j, k] = [float(row[t]) / n for t in TARGETS]
    require(
        np.isfinite(rates).all() and (rates >= 0).all() and np.all(rates[:, :, :, :5] <= 1 + 1e-12)
    )
    require(np.all(np.diff(rates, axis=2) >= -1e-12))
    hit, source, dcg, lp, adj, words = np.moveaxis(rates, 3, 0)
    require(
        np.all(
            (dcg <= hit + 1e-10) & (lp <= hit + 1e-10) & (adj <= dcg + 1e-10) & (adj <= lp + 1e-10)
        )
    )
    require(np.array_equal(hit[:, :, 0], dcg[:, :, 0]) and np.all(np.diff(words, axis=2) > 0))
    rows = []
    for split in (*COUNTS, "all"):
        take = np.array([split == "all" or r["split"] == split for r in spine])
        require(take.sum() > 0)
        avg = rates[take].mean(axis=0)
        for j, k in product(range(len(METHODS)), range(len(K))):
            a = avg[j, k]
            rows.append(
                dict(
                    split=split,
                    books=int(take.sum()),
                    questions=30 * int(take.sum()),
                    method=METHODS[j],
                    k=K[k],
                    hits=int(round(a[0] * 30 * take.sum())),
                    recall=a[0],
                    original=a[1],
                    dcg=a[2],
                    penalty=a[3],
                    weighted=a[4],
                    words=a[5],
                )
            )
    pairs = [("all", k) for k in METHODS if k != "all"]
    pairs.extend(
        [
            ("fusion", "without"),
            ("field", "alone"),
            ("field", "bm25max"),
            ("field", "grid4"),
            ("field", "grid16"),
            ("field", "grid96"),
        ]
    )
    effects = []
    counts = np.random.default_rng(120301).multinomial(
        len(spine), np.full(len(spine), 1 / len(spine)), size=10000
    )
    for a, b in pairs:
        diff = rates[:, METHODS.index(a)] - rates[:, METHODS.index(b)]
        dr = (counts @ diff.reshape(len(spine), -1) / len(spine)).reshape(
            len(counts), *diff.shape[1:]
        )
        bounds = np.quantile(dr, [0.025, 0.975], axis=0)
        for j in range(len(K)):
            base = dict(method=a, against=b, k=K[j])
            for t, idx in (("hit", 0), ("discount", 2), ("penalty", 3), ("words", 5)):
                base[t] = diff[:, j, idx].mean()
                base[t + "_low"] = bounds[0, j, idx]
                base[t + "_high"] = bounds[1, j, idx]
            effects.append(base)
    return rows, effects


def report(export):
    check_seals("GUTEN-DATA", "GUTEN-RETRIEVAL", "GUTEN-RETRIEVAL-BOOKS")
    with gzip.open(LOG, "rt") as f:
        rows = summarize(catalog(), list(csv.DictReader(f)))
    for name, y in zip(NAMES, rows, strict=True):
        if export:
            require(not (RESULTS / (name + ".csv")).exists())
            write(name, y)
        print(name, compare(records(name), y))


if __name__ == "__main__":
    require(sys.argv[1:] in (["grade"], ["export"], ["check"]))
    if sys.argv[1] == "grade":
        grade()
    else:
        report(sys.argv[1] == "export")
