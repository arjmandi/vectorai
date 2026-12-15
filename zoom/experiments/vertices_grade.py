"""Grade all test requests against the source alignments after numerical ranks are frozen."""

from collections import defaultdict

import numpy as np

from src.edge_data import digest
from src.shelves_grade import TASK, report
from src.vertex_data import INPUT, N, earlier, ptr, questions, text, titles
from src.vertex_score import SEED, group, paired, transitions
from src.vertex_study import (
    CHECKS,
    agreed,
    folder,
    read_book,
    read_csv,
    verify,
)

from .bearings_grade import FIELDS, quality
from .common import write
from .hop_eval import Evidence
from .volume_data import full, gold


def check():
    if TASK != FIELDS or len(SEED) != 2:
        raise ValueError("Different tasks")
    for manifest, files in (
        ("VERTICES-MENU.sha256", ("VERTICES-MENU.md",)),
        ("VERTICES-CHOICES.sha256", ("results/vertices_choices.csv",)),
        ("VERTICES-TEST-READY.sha256", ("results/vertices_test_seals.csv",)),
        ("VERTICES-TEST-READ.sha256", ("results/vertices_test_ranks.csv",)),
    ):
        verify(manifest, files)
    contract = agreed("test")
    inventory = read_csv("test_ranks")
    if tuple(int(x["book"]) for x in inventory) != titles("test"):
        raise ValueError("Missing or repeated volume")
    keys = set(CHECKS) | {v.key for v in contract}
    for b, row in zip(titles("test"), inventory, strict=True):
        meta = read_book(b, contract)
        if (
            row["packets"] != digest(folder(b) / "sealed.json")
            or row["questions"] != digest(questions(b))
            or row["orders"] != digest(folder(b) / "orders.npz")
            or row["baseline"] != digest(earlier(b))
            or row["alternative"] != digest(INPUT / f"scores-{b}.npz")
            or row["trained"] != digest(INPUT / f"pred-local-{b}.npz")
            or meta["source"] != row["source"]
        ):
            raise ValueError("Check original rankings")
        with np.load(folder(b) / "orders.npz", allow_pickle=False) as d:
            if {k for k in d.files if not k.startswith("metric_")} != keys:
                raise ValueError("Missing method")
    return sorted(keys)


def measure(orders, key, meta):
    ids = orders[key]
    truth = orders["reference"][:, :8]
    overlap = (ids[:, :8, None] == truth[:, None, :]).any(axis=2).mean(axis=1)
    if "metric_" + key in orders:
        detail = orders["metric_" + key]
        np.testing.assert_array_equal(overlap, detail[:, 2])
    else:
        if key not in ("trained", "bm", "dense", "mixed"):
            raise ValueError("Missing comparison")
        detail = np.full((meta.n, 9), np.nan)
        detail[:, 2] = overlap
        detail[:, 5] = overlap == 1.0
    return np.column_stack((detail, quality(meta, ids)))


def read_all():
    keys = check()
    requests = []
    by_key = defaultdict(list)
    inputs = []
    for b in titles("test"):
        x = full(b)
        meta = Evidence(x, gold(b))
        requests.append((np.full(meta.n, b), meta.hops, meta.strict, meta.aligned))
        with np.load(folder(b) / "orders.npz", allow_pickle=False) as choices:
            for name in keys:
                by_key[name].append(measure(choices, name, meta))
        inputs.append(
            dict(
                book=b,
                work=35 if b == 37 else b,
                questions=meta.n,
                groups=len(x["docs"]),
                words=int(np.sum(meta.lengths)),
                positions=int(ptr(b)[-1]),
                max_length=int(np.max(np.diff(ptr(b)))),
                limit=int((np.diff(ptr(b)) == 300).sum()),
                query_rows=N * meta.n,
                source=digest(text(b)),
                labels=digest(INPUT / f"evaluation-{b}.json"),
            )
        )
    scores = {name: np.vstack(blocks) for name, blocks in by_key.items()}
    books, hops, strict, aligned = [np.concatenate(t) for t in zip(*requests, strict=True)]
    if (len(books), len(np.unique(group(books))), len(scores)) != (1953, 19, 32):
        raise ValueError("Wrong question population")
    return books, hops, strict, aligned, scores, inputs


def aggregate(books, hops, strict, aligned, scores):
    # Report individual editions and each independent work separately.
    rows = []
    for label, valid in (("all", np.ones(len(books), bool)), ("drop37", books != 37)):
        order = np.flatnonzero(valid)
        work = group(books)
        order = order[np.argsort(work[order], kind="stable")]
        table = report(
            {k: v[order] for k, v in scores.items()},
            work[order],
            hops[order],
            strict[order],
            aligned[order],
        )
        for r in table:
            rows.append(dict(panel=label, **r))
    editions = [
        r for r in report(scores, books, hops, strict, aligned) if not isinstance(r["book"], str)
    ]
    return rows, editions


def main():
    books, hops, strict, aligned, scores, inputs = read_all()
    rows, editions = aggregate(books, hops, strict, aligned, scores)
    pairs = [
        r for drop in (False, True) for unit in SEED for r in paired(books, scores, unit, drop)
    ]
    flips = transitions(books, scores, hops, aligned)
    for name, value in (
        ("quality", rows),
        ("editions", editions),
        ("pairs", pairs),
        ("changes", flips),
        ("inventory", inputs),
    ):
        write("vertices_" + name, value)
    for r in pairs:
        if r["subset"] == "all":
            print(
                r["unit"],
                r["reader"],
                r["control"],
                r["metric"],
                *(round(float(r[k]), 5) for k in ("estimate", "lower", "upper")),
                flush=True,
            )
    print(
        "verified",
        len(books),
        int(strict.sum()),
        int(aligned.sum()),
        len(rows),
        len(flips),
        flush=True,
    )


if __name__ == "__main__":
    main()
