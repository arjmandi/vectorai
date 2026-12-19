"""Grade sealed chapter addresses against descriptions using two independent readers."""

import csv
import gzip
from collections import Counter
from hashlib import sha256
from time import perf_counter as clock

import numpy as np
from rapidfuzz.distance import LCSseq
from scipy.sparse import csr_matrix

from src.data import RESULTS
from src.emphasis import METHODS
from src.landmarks import terms
from src.portrait import CAPS, ensure
from src.velocity_store import check_seals

from .common import write
from .emphasis_write import CONTRACT, TARGET, store_csv, unpack
from .portrait_judge import tokens
from .portrait_write import runs
from .reader_replay import records
from .story_data import load, targets

PATH = RESULTS / "emphasis_chapters.csv.gz"


def bm25(query, displays):
    """Queries are distinct stems. Collection statistics come just from the visible text."""
    n = len(displays)
    ensure(n >= 2 and query)
    length = np.array([sum(c.values()) for c in displays])
    adj = 0.25 + 0.75 * length / max(1.0, length.mean())
    freq = Counter(t for c in displays for t in c)
    index = {x: i for i, x in enumerate(sorted(freq))}
    vals, rows, cols = [], [], []
    for i, c in enumerate(displays):
        for x, t in c.items():
            w = np.log((n + 1) / (freq[x] + 0.5)) * (2.2 * t) / (t + 1.2 * adj[i])
            rows.append(i)
            vals.append(w)
            cols.append(index[x])
    d = csr_matrix((vals, (rows, cols)), shape=(n, len(index)))
    terms0 = [sorted({index[t] for t in row if t in index}) for row in query]
    idx = np.array([i for v in terms0 for i in v], int)
    boundaries = np.cumsum([0, *map(len, terms0)])
    q = csr_matrix((np.ones(len(idx)), idx, boundaries), shape=(len(terms0), len(index)))
    return (q @ d.T).toarray()


def lcs_and_floor(text, prior, removed, references):
    ensure(0 <= removed <= len(prior) and len(prior) - removed <= len(text))
    measured = []
    floor = []
    for y in references:
        d = max(1, len(text) + len(y))
        m = LCSseq.similarity(text, y)
        least = max(0, LCSseq.similarity(prior, y) - removed)
        ensure(m >= least)
        measured.append(2 * m / d)
        floor.append(2 * least / d)
    return np.mean(measured), np.mean(floor)


def evaluate(model, split, bid, masks, contract):
    from .chapter_match import normalized, ranks

    mark = clock()
    ed = load(split, bid)
    text = ed.units()
    ranges = [(a, b) for a, b, yes in ed.ranges if yes]
    mask = unpack(masks, ed.costs, ranges)
    human = targets(split, bid)["chapters"]
    n = len(ranges)
    ensure(n == len(human) > 1 and all(human))
    index = {}

    def add(s):
        return index.setdefault(s, len(index))

    query = [[add(x) for x in group] for group in human]
    chosen = {}
    counts = {}
    for j, (a, b) in enumerate(ranges):
        source = " ".join(text[a:b])
        source_key = add(source)
        for s in range(len(CAPS)):
            chosen["source", s, j] = source_key
            counts["source", s, j] = (len(source.split()), 1)
        for k, name in enumerate(METHODS):
            for s in range(len(CAPS)):
                v = np.flatnonzero(mask[k, s, a:b]) + a
                line, pieces = runs(ed, v)
                chosen[name, s, j] = add(line)
                r = contract[name, s, j]
                counts[name, s, j] = (int(r["words"]), int(r["runs"]))
                ensure(counts[name, s, j] == (len(line.split()), pieces))
    cells = list(index)
    ready = clock()
    matrix = normalized(model, cells, batch=32)
    neural = clock()
    ensure(np.isfinite(matrix).all())
    words = [tokens(t) for t in cells]
    stems = [Counter(terms(t)) for t in cells]
    idx = [i for row in query for i in row]
    q = [stems[i] for i in idx]
    borders = np.cumsum([0, *map(len, query)])
    out = []
    lexical = 0.0
    for name in (*METHODS, "source"):
        for s in range(len(CAPS)):
            loc = [chosen[name, s, j] for j in range(n)]
            hints = matrix[idx] @ matrix[loc].T
            start = clock()
            keyword = bm25(q, [stems[i] for i in loc])
            lexical += clock() - start
            for j in range(n):
                ids = slice(borders[j], borders[j + 1])
                cosine, top, rank, margin = np.mean([ranks(v, j) for v in hints[ids]], 0)
                _, hit, rr, _ = np.mean([ranks(v, j) for v in keyword[ids]], 0)
                prior = words[chosen["specialist", s, j]]
                x = words[loc[j]]
                count, pieces = counts[name, s, j]
                if name == "source":
                    drop = 0
                else:
                    r = contract[name, s, j]
                    ensure(len(x) == int(r["tokens"]) and len(prior) == int(r["prior"]))
                    drop = len(prior) - int(r["common"])
                rouge, floor = lcs_and_floor(x, prior, drop, [words[v] for v in query[j]])
                out.append(
                    dict(
                        split=split,
                        book=bid,
                        method=name,
                        branch=j + 1,
                        slot=s,
                        n=n,
                        references=len(query[j]),
                        top=top,
                        reciprocal=rank,
                        cosine=cosine,
                        margin=margin,
                        lexical=hit,
                        rr=rr,
                        rougeL=rouge,
                        floor=floor,
                        words=count,
                        runs=pieces,
                    )
                )
    return out, dict(
        split=split,
        book=bid,
        unique=len(cells),
        words=sum(len(v.split()) for v in cells),
        prep=ready - mark,
        encode=neural - ready,
        bm25=lexical,
        total=clock() - mark,
    )


def main():
    import torch

    from .article_cosine import Independent

    torch.set_num_threads(1)
    check_seals(
        "EMPHASIS-PLAN", "EMPHASIS-CODE", "EMPHASIS-MASKS", "EMPHASIS-JUDGE", "PORTRAIT-GRADE"
    )
    ensure(not PATH.exists())
    model = Independent()
    rows = []
    times = []
    with np.load(TARGET) as f, gzip.open(CONTRACT, "rt") as file:
        reader = csv.DictReader(file)
        for r in records("emphasis_cost"):
            label, bid, n = r["split"], r["book"], int(r["chapters"])
            array = f[f"{label}_{bid}"]
            ensure(sha256(array.tobytes()).hexdigest() == r["masks"])
            ensure(sha256(load(label, bid).text.encode()).hexdigest() == r["source"])
            contract = {}
            for _ in range(len(METHODS) * n * len(CAPS)):
                row = next(reader)
                key = row["method"], int(row["slot"]), int(row["branch"]) - 1
                ensure(key not in contract and (row["split"], row["book"]) == (label, bid))
                contract[key] = row
            obs, counts = evaluate(model, label, bid, array, contract)
            rows.extend(obs)
            times.append(counts)
            print(label, bid, len(obs), round(counts["total"], 3), flush=True)
        ensure(next(reader, None) is None)
    store_csv(PATH, rows)
    write("emphasis_judge", times)


if __name__ == "__main__":
    main()
