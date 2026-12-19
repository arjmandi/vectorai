"""Grade all sealed lists using only the two public files and ranking tensors."""

import csv
import sys
from collections import defaultdict

import numpy as np

from src.guten_audit import ROOT, ensure, paired, summaries

from .guten_audit import OUT, RANKING, grade, save

# Do not import inference modules in the public score rerun.
ARMS = ("original", "four", "additive", "gaussian175", "gaussian36")
TAGS = ("initial", "prior_only", "all", "without_reader", "cheap", "modern", "whole", "cross")
RIVAL = ("four", "gaussian175", "gaussian36")


def contrasts():
    tests = []
    for stage in TAGS:
        main = "original__" + stage
        for group, alts in (
            ("omit", ["four"]),
            ("gaussian175", ["gaussian175"]),
            ("gaussian36", ["gaussian36"]),
            ("additive", ["additive"]),
            ("direct", RIVAL),
            ("all_other", ARMS[1:]),
        ):
            tests.append((main, group, [arm + "__" + stage for arm in alts]))
    tests.append(
        (
            "original__all",
            "direct_rerankers",
            [arm + "__" + s for arm in RIVAL for s in TAGS if s != "prior_only"],
        )
    )
    return tests


def read(key):
    with (OUT / ("guten_controls_" + key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def time_summary(records):
    out = []
    for arm in ARMS:
        eligible = [r for r in records if r["arm"] == arm]
        books = defaultdict(list)
        for r in eligible:
            books[int(r["book"])].append(r["kind"])
            ensure(int(r["pairs"]) == 30 * (20 if r["kind"] == "whole" else 32))
            ensure(int(r["padded"]) >= int(r["tokens"]) > 0)
        ensure(sorted(books) == list(range(100)))
        ensure(
            all(sorted(keys) == ["cross", "modern", "reader", "whole"] for keys in books.values())
        )
        for k in ("combined", "cross", "modern", "reader", "whole"):
            subset = [r for r in eligible if k == "combined" or r["kind"] == k]
            out.append(
                dict(
                    arm=arm,
                    kind=k,
                    n=3000,
                    **{
                        tag: sum(int(r[tag]) for r in subset)
                        for tag in ("pairs", "calls", "tokens", "padded", "split", "batches")
                    },
                    seconds=sum(float(r["seconds"]) for r in subset),
                )
            )
    return out


def layers(order, names, ids):
    with np.load(RANKING, allow_pickle=False) as z:
        ensure(np.array_equal(z["order"], order))
        old = z["ranks"]
        methods = z["methods"].tolist()
    for j, k in enumerate(names):
        arm, stage = k.split("__")
        if arm == "original" or (arm == "four" and stage == "initial"):
            target = (
                "without"
                if arm == "four"
                else dict(initial="fusion", prior_only="all").get(stage, stage)
            )
            ensure(np.array_equal(ids[:, :, j], old[:, :, methods.index(target)]))
    return ids


def run(mode):
    ensure(mode in ("export", "verify"))
    with np.load(ROOT / "results" / "guten_controls_ranks.npz", allow_pickle=False) as z:
        order, names = z["order"], z["names"].tolist()
        ensure(names == [arm + "__" + k for arm in ARMS for k in TAGS])
        ranks = layers(order, names, z["ranks"])
    stats, groups, hits, source, first = grade(ranks, names, order)
    ensure(sum(v["literal"] for v in stats) == 2474)
    comparisons = paired(names, hits, contrasts())
    costs = time_summary(read("cost"))
    scores = summaries(names, hits, first, source)
    for k, table in (("comparisons", comparisons), ("outcomes", scores), ("work", costs)):
        save("guten_controls_" + k, table, mode)
    # A compact book-level audit for independent paired draws without model outputs.
    detail = [
        dict(book=r["book"], method=r["method"], k=r["k"], hits=r["hits"], words=r["words"])
        for r in groups
        if r["method"].endswith(("__initial", "__prior_only", "__all"))
    ]
    save("guten_controls_books", detail, mode)


if __name__ == "__main__":
    run(sys.argv[1])
