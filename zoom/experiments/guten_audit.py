"""Recheck the original release against each recorded per-book score before interpreting gains."""

import csv
import gzip
import io
import sys

import numpy as np

from src.guten_audit import (
    CHECKSUMS,
    CUTS,
    ROOT,
    ensure,
    evaluate,
    locate,
    open_release,
    paired,
    sha,
    summaries,
)

OUT = ROOT / "results"
FILES = ROOT / "tmp" / "fable" / "sources"
RANKING = ROOT / "output" / "guten_ranks.npz"


def save(name, table, mode):
    path = OUT / (name + ".csv")
    buf = io.StringIO()
    w = csv.DictWriter(buf, list(table[0]), lineterminator="\n")
    w.writeheader()
    for r in table:
        w.writerow(
            {
                k: format(v, ".10f") if isinstance(v, (np.floating, float)) else v
                for k, v in r.items()
            }
        )
    data = buf.getvalue().encode()
    if mode == "verify" or path.exists():
        ensure(path.read_bytes() == data, "Mismatched " + name)
    else:
        with path.open("xb") as f:
            f.write(data)
    print(mode, name, len(table))


def grade(ranks, names, order, validate=False):
    ensure(len(set(names)) == len(names))
    ensure(ranks.shape == (100, 30, len(names), 20))
    archive = {}
    if validate:
        with gzip.open(OUT / "guten_retrieval_books.csv.gz", "rt") as f:
            for r in csv.DictReader(f):
                k = (int(r["book"]), r["method"], int(r["k"]))
                ensure(k not in archive and int(r["n"]) == 30)
                archive[k] = r
        ensure(len(archive) == 10000 and len(names) == 20)
    n = 0
    qset = set()
    stats = []
    hits = []
    groups = []
    for pos, (b, passages, questions) in enumerate(open_release(FILES)):
        ensure(order[pos] == b)
        qset.update(r["Question"] for r in questions)
        size = np.array([len(t.split()) for t in passages])
        target_words = np.array([len(r["Chunk Must Contain"].split()) for r in questions])
        labels = np.array([int(r["Chunk ID"]) for r in questions])
        valid, a = locate(passages, questions)
        stats.append(dict(book=b, questions=len(questions), passages=len(passages), **a))
        rank, source, first, totals = evaluate(ranks[pos], valid, labels, size, target_words)
        hits.append((rank, source, first))
        for cut, values in zip(CUTS, totals, strict=True):
            for j, name in enumerate(names):
                metrics = {k: v[j] for k, v in values.items()}
                if validate:
                    row = archive.pop((b, name, cut))
                    for metric, value in metrics.items():
                        ensure(abs(float(row[metric]) - value) < 1e-8, f"Book {b} {name} {metric}")
                groups.append(dict(book=b, method=name, k=cut, **metrics))
                n += 1
        if not (pos + 1) % 20:
            print("books", pos + 1, n, flush=True)
    ensure(not archive and n == 500 * len(names))
    print("distinct question strings", len(qset))
    ranks, original, first = (np.stack(x) for x in zip(*hits, strict=True))
    return stats, groups, ranks, original, first


def main(mode):
    ensure(mode in ("export", "verify"))
    ensure(sha(RANKING) == CHECKSUMS["guten_ranks"])
    with np.load(RANKING, allow_pickle=False) as x:
        order, names, ranks = x["order"], x["methods"].tolist(), x["ranks"]
    stats, _, rank, source, first = grade(ranks, names, order, validate=True)
    tests = [
        ("fusion", "without", ["without"]),
        ("fusion", "single", ["bm25", "dense", "bm25max", "densemax"]),
        ("all", "without", ["without"]),
        ("all", "fusion", ["fusion"]),
        ("all", "best_other", [n for n in names if n != "all"]),
    ]
    contrasts = paired(names, rank, tests)
    save("guten_audit_targets", stats, mode)
    save("guten_audit_costs", summaries(names, rank, first, source), mode)
    save("guten_audit_pairs", contrasts, mode)


if __name__ == "__main__":
    main(sys.argv[1])
