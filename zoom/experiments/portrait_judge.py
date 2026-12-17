"""Grade fixed displays against chapter descriptions with the earlier independent encoder."""

import csv
import gzip
import io
from hashlib import sha256
from time import perf_counter as clock

import numpy as np
from rapidfuzz.distance import LCSseq

from src.data import RESULTS
from src.portrait import CAPS, METHODS, ensure
from src.story_signals import LEX
from src.velocity_store import check_seals

from .common import write
from .portrait_write import TARGET, positions, runs
from .reader_replay import records
from .story_data import load, targets

PATH = RESULTS / "portrait_chapters.csv.gz"


def tokens(s):
    return tuple(LEX.findall(s.lower()))


def lcs(text, answers):
    x = tokens(text)
    return np.mean([2 * LCSseq.similarity(x, y) / max(1, len(x) + len(y)) for y in answers])


def evaluate(model, split, bid, ed, ranges, index):
    from .chapter_match import normalized, ranks

    human = targets(split, bid)["chapters"]
    n = len(ranges)
    ensure(len(human) == n and n > 1 and all(human))
    table = {}

    def add(x):
        return table.setdefault(x, len(table))

    all_terms = [list(map(tokens, answer)) for answer in human]
    rows = [list(map(add, answer)) for answer in human]
    complete = ed.units()
    chosen = {}
    counts = {}
    for j, (a, b) in enumerate(ranges):
        source = " ".join(complete[a:b])
        chosen["source", 0, j] = add(source)
        counts["source", 0, j] = (len(source.split()), 1, 0)
        for k, method in enumerate(METHODS):
            seen = set()
            for s, cap in enumerate(CAPS):
                addresses = np.flatnonzero(index[k, s, a:b]) + a
                text, nruns = runs(ed, addresses)
                words = len(text.split())
                lost = int(ed.costs[sorted(seen - set(addresses))].sum())
                ensure(
                    words == ed.costs[addresses].sum() <= cap and (method == "restart" or not lost)
                )
                chosen[method, s, j] = add(text)
                counts[method, s, j] = (words, nruns, lost)
                seen = set(addresses)
    payload = list(table)
    start = clock()
    matrix = normalized(model, payload, batch=32)
    seconds = clock() - start
    ensure(np.isfinite(matrix).all())
    results = []
    for name in (*METHODS, "source"):
        for s in range(len(CAPS)):
            slot = 0 if name == "source" else s
            key = [chosen[name, slot, j] for j in range(n)]
            cand = matrix[key]
            for j in range(n):
                vals = matrix[rows[j]] @ cand.T
                cosine, top, rank, margin = np.mean([ranks(v, j) for v in vals], 0)
                words, num, lost = counts[name, slot, j]
                results.append(
                    dict(
                        split=split,
                        book=bid,
                        method=name,
                        slot=s,
                        branch=j + 1,
                        n=n,
                        references=len(rows[j]),
                        cosine=cosine,
                        top=top,
                        reciprocal=rank,
                        margin=margin,
                        rougeL=lcs(payload[key[j]], all_terms[j]),
                        words=words,
                        runs=num,
                        lost=lost,
                    )
                )
    return results, dict(
        split=split,
        book=bid,
        unique=len(table),
        words=sum(len(v.split()) for v in payload),
        encode=seconds,
    )


def main():
    import torch

    from .article_cosine import Independent

    torch.set_num_threads(1)
    check_seals("PORTRAIT-PLAN", "PORTRAIT-WRITER", "PORTRAIT-POSITIONS", "PORTRAIT-GRADE")
    source = records("portrait_cost")
    model = Independent()
    output = []
    accounting = []
    with np.load(TARGET) as f:
        ensure(len(source) == len(f) == len(set(f)))
        for r in source:
            start = clock()
            split, bid = r["split"], r["book"]
            ed = load(split, bid)
            arrays = f[f"{split}_{bid}"]
            ensure(
                sha256(ed.text.encode()).hexdigest() == r["source"]
                and sha256(arrays.tobytes()).hexdigest() == r["positions"]
            )
            ranges = [(a, b) for a, b, yes in ed.ranges if yes]
            mask = positions(arrays, ed, ranges)
            rows, timing = evaluate(model, split, bid, ed, ranges, mask)
            output.extend(rows)
            timing["total"] = clock() - start
            accounting.append(timing)
            print(split, bid, len(ranges), len(rows), round(timing["total"], 3), flush=True)
    with gzip.GzipFile(filename=str(PATH), mode="wb", mtime=0) as f, io.TextIOWrapper(f) as stream:
        writer = csv.DictWriter(stream, fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)
    write("portrait_judge", accounting)


if __name__ == "__main__":
    main()
