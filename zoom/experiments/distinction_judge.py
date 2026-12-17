"""Evaluate sealed source views under the historical MiniLM and BM25 protocols."""

import csv
import gzip
import sys
from collections import Counter
from hashlib import sha256
from time import perf_counter as clock

import numpy as np
from rapidfuzz.distance import LCSseq

from src.data import RESULTS
from src.distinction import PREVIOUS
from src.distinction_labels import words
from src.landmarks import terms
from src.portrait import CAPS, ensure
from src.velocity_store import check_seals

from .common import write
from .distinction_write import TARGET, address, configuration, open_masks, prior
from .emphasis_judge import bm25
from .emphasis_write import store_csv
from .portrait_write import runs
from .reader_replay import records
from .story_data import load, targets


def evaluate(model, split, bid, edition, sets, contract):
    from .chapter_match import normalized, ranks

    start = clock()
    accounts = targets(split, bid)["chapters"]
    bounds = [(a, b) for a, b, yes in edition.ranges if yes]
    n = len(accounts)
    ensure(len(bounds) == n > 1 and all(accounts))
    table = {}

    def add(text):
        return table.setdefault(text, len(table))

    owner = [[add(s) for s in t] for t in accounts]
    wanted = [t for group in owner for t in group]
    ptr = np.cumsum([0, *map(len, owner)])
    chosen = {}
    counts = {}
    for name, masks in sets.items():
        for j, (a, b) in enumerate(bounds):
            for k, cap in enumerate(CAPS):
                v = next(contract)
                ensure(
                    (v["split"], v["book"], v["method"], int(v["chapter"]), int(v["slot"]))
                    == (split, bid, name, j + 1, k)
                )
                addresses = a + np.flatnonzero(masks[k, a:b])
                text, nruns = runs(edition, addresses)
                counts[name, k, j] = dict(
                    words=len(text.split()),
                    runs=nruns,
                    lexical=len(words(text)),
                    dropped=int(v["dropped"]),
                    common=int(v["common"]),
                )
                ensure(
                    len(text.split()) <= cap
                    and all(int(v[h]) == u for h, u in counts[name, k, j].items())
                )
                chosen[name, k, j] = add(text)
    strings = list(table)
    ready = clock()
    vectors = normalized(model, strings, batch=32)
    ensure(np.isfinite(vectors).all())
    judged = clock()
    texts = [words(x) for x in strings]
    stems = [Counter(terms(x)) for x in strings]
    query = [stems[i] for i in wanted]
    rows = []
    for name in sets:
        for k in range(3):
            idx = [chosen[name, k, j] for j in range(n)]
            scores = vectors[wanted] @ vectors[idx].T
            lexical = bm25(query, [stems[t] for t in idx])
            for j in range(n):
                block = slice(ptr[j], ptr[j + 1])
                cosine, top, rank, margin = np.mean([ranks(v, j) for v in scores[block]], axis=0)
                _, hit, rr, _ = np.mean([ranks(v, j) for v in lexical[block]], axis=0)
                x = texts[idx[j]]
                lcs = np.mean(
                    [
                        2 * LCSseq.similarity(x, texts[y]) / max(1, len(x) + len(texts[y]))
                        for y in owner[j]
                    ]
                )
                entry = counts[name, k, j]
                rows.append(
                    dict(
                        split=split,
                        book=bid,
                        method=name,
                        slot=k,
                        branch=j + 1,
                        n=n,
                        references=len(owner[j]),
                        top=top,
                        reciprocal=rank,
                        cosine=cosine,
                        margin=margin,
                        lexical=hit,
                        rr=rr,
                        rougeL=lcs,
                        words=entry["words"],
                        units=entry["lexical"],
                        runs=entry["runs"],
                        common=entry["common"],
                        dropped=entry["dropped"],
                    )
                )
    stats = dict(
        split=split,
        book=bid,
        unique=len(strings),
        words=sum(len(v.split()) for v in strings),
        prep=ready - start,
        encode=judged - ready,
        metrics=clock() - judged,
        total=clock() - start,
    )
    return rows, stats


def main(split):
    import torch

    from .article_cosine import Independent

    torch.set_num_threads(1)
    check_seals(
        "DISTINCTION-PLAN",
        "DISTINCTION-MENU",
        "DISTINCTION-WRITER",
        "DISTINCTION-JUDGE",
        "DISTINCTION-" + split.upper() + "-POSITIONS",
        "EMPHASIS-MASKS",
        "EMPHASIS-JUDGE",
    )
    prefix = "distinction_" + split + "_"
    file = RESULTS / (prefix + "grades.csv.gz")
    ensure(not file.exists())
    records0 = {r["book"]: r for r in records("emphasis_cost") if r["split"] == split}
    settings = configuration(split)
    model = Independent()
    results = []
    timing = []
    with (
        np.load(address(split)) as f,
        np.load(TARGET) as old,
        gzip.open(RESULTS / (prefix + "contract.csv.gz"), "rt") as s,
    ):
        contract = csv.DictReader(s)
        ensure(set(f) == set(records0))
        for row in records(prefix + "cost"):
            bid = row["book"]
            ed = load(split, bid)
            baseline = prior(split, ed, records0[bid], old[split + "_" + bid])
            blob = f[bid]
            ensure(sha256(blob.tobytes()).hexdigest() == row["sha"])
            display = open_masks(blob, ed, settings, baseline)
            ensure(tuple(display) == (*PREVIOUS, *settings))
            rows, stats = evaluate(model, split, bid, ed, display, contract)
            results.extend(rows)
            timing.append(stats)
            print(split, bid, len(timing), stats["unique"], round(stats["total"], 3), flush=True)
        ensure(next(contract, None) is None and len(timing) == len(records0))
    store_csv(file, results)
    write(prefix + "judge", timing)


if __name__ == "__main__":
    ensure(sys.argv[1:] in (["val"], ["test"]))
    main(sys.argv[1])
