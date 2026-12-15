"""Open annotations only after the ranks are recorded for all twelve substitutions."""

import csv
from collections import defaultdict

import numpy as np

from src.edge_data import digest
from src.twins_read import READERS
from src.twins_score import SEED, paired
from src.vertex_data import MODEL, RESULTS, earlier, questions, text, titles
from src.vertex_score import group, transitions
from src.vertex_study import folder, verify

from .common import write
from .hop_eval import Evidence
from .twins_read import check, target
from .vertices_grade import aggregate, measure
from .volume_data import full, gold


def read_all():
    check("test")
    verify("TWINS-TEST.sha256", ("results/twins_test_ranks.csv",))
    verify("VERTICES-TEST-READ.sha256", ("results/vertices_test_ranks.csv",))
    with (RESULTS / "twins_test_ranks.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (RESULTS / "vertices_test_ranks.csv").open() as f:
        old = list(csv.DictReader(f))
    requests = []
    by_key = defaultdict(list)
    for b, row, r in zip(titles("test"), rows, old, strict=True):
        earlier_orders = folder(b) / "orders.npz"
        if (
            int(row["book"]) != b
            or row["orders"] != digest(target(b))
            or row["questions"] != digest(questions(b))
            or row["source"] != digest(text(b))
            or row["baseline"] != digest(earlier(b))
            or row["tokenizer"] != digest(MODEL / "tokenizer.json")
            or int(r["book"]) != b
            or r["orders"] != digest(earlier_orders)
        ):
            raise ValueError("Changed inputs or ranks")
        meta = Evidence(full(b), gold(b))
        requests.append((np.full(meta.n, b), meta.hops, meta.strict, meta.aligned))
        with (
            np.load(target(b), allow_pickle=False) as order,
            np.load(earlier_orders, allow_pickle=False) as prior,
        ):
            np.testing.assert_array_equal(order["reference"], prior["reference"])
            for name in ("reference", *READERS):
                by_key[name].append(measure(order, name, meta))
            for name in ("half", "trained", "bm", "dense", "mixed"):
                by_key[name].append(measure(prior, name, meta))
    panel = {k: np.vstack(v) for k, v in by_key.items()}
    books, hops, strict, aligned = [np.concatenate(t) for t in zip(*requests, strict=True)]
    if (len(books), len(np.unique(group(books))), len(panel)) != (1953, 19, 18):
        raise ValueError("Wrong question population")
    return books, hops, strict, aligned, panel


def main():
    books, hops, strict, aligned, panel = read_all()
    rows, editions = aggregate(books, hops, strict, aligned, panel)
    pairs = [r for drop in (False, True) for u in SEED for r in paired(books, panel, u, drop)]
    flips = transitions(books, panel, hops, aligned)
    for name, value in (
        ("quality", rows),
        ("editions", editions),
        ("pairs", pairs),
        ("changes", flips),
    ):
        write("twins_" + name, value)
    for r in pairs:
        if r["subset"] == "all" and r["unit"] == "work":
            print(
                r["reader"],
                r["control"],
                r["metric"],
                *(round(float(r[k]), 5) for k in ("estimate", "lower", "upper")),
                flush=True,
            )
    print("verified", len(books), int(strict.sum()), int(aligned.sum()), len(rows), flush=True)


if __name__ == "__main__":
    main()
