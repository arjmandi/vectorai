"""Same outputs as before. Independently re-encode by source piece. Change only the scorer."""

import hashlib
from collections import Counter
from functools import lru_cache
from time import perf_counter as clock

from src.data import RESULTS, key
from src.lotus import NAMES, parts, trial
from src.velocity_store import check_seals
from src.wisteria import METHODS, WIDTHS

from .common import write
from .guten_capture import METHODS as ORIGINAL
from .guten_data import catalog, inputs, require
from .guten_marks import labels
from .reader_replay import records
from .wisteria_read import config


def one(meta, rank, targets, tokenizer):
    start = clock()
    book = inputs(meta)
    idx = int(meta["book"])
    truth = sorted(targets, key=lambda r: key(r["Question"]))
    require([g["Question"] for g in truth] == book.questions)

    @lru_cache(maxsize=None)
    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=True)

    total = Counter()
    audit = hashlib.sha256()
    for i, rec in enumerate(truth):
        gold = rec["Chunk Must Contain"]
        for name in METHODS:
            ids = rank[i, ORIGINAL.index(name)]
            for k, context in zip(WIDTHS, parts(book.chunks, ids, encode, decode), strict=True):
                require(context.tokens == k)
                audit.update(hashlib.sha256(context.text.encode()).digest())
                stats = trial(gold, context)
                require(tuple(stats) == NAMES)
                total[(name, k, tuple(stats.values()))] += 1
    rows = [
        dict(book=idx, method=name, width=k, **dict(zip(NAMES, values, strict=True)), n=n)
        for (name, k, values), n in sorted(total.items())
    ]
    stats = encode.cache_info()
    encode.cache_clear()
    return rows, dict(
        book=idx,
        contexts=sum(total.values()),
        sha256=audit.hexdigest(),
        encodes=stats.misses,
        reused=stats.hits,
        seconds=clock() - start,
    )


def main():
    check_seals("WISTERIA-READ", "WISTERIA-RESULTS", "LOTUS-PLAN", "LOTUS-CORE")
    require(not (RESULTS / "lotus_counts.csv").exists())
    tok, ranks = config()
    stats = []
    data = []
    split = None
    start = clock()
    for meta, receipt in zip(catalog(), records("wisteria_record"), strict=True):
        i = int(meta["book"])
        if meta["split"] != split:
            split = meta["split"]
            truth = labels(split)
        rows, info = one(meta, ranks[i], truth[i], tok)
        require(
            receipt["book"] == meta["book"]
            and info["contexts"] == 1440
            and info["sha256"] == receipt["sha256"],
            "The returned context changed",
        )
        data.extend(rows)
        stats.append(info)
        print(
            len(stats),
            i,
            info["encodes"],
            round(info["seconds"], 2),
            round(clock() - start, 2),
            flush=True,
        )
    require(len(stats) == 100)
    write("lotus_counts", data)
    write("lotus_record", stats)


if __name__ == "__main__":
    main()
