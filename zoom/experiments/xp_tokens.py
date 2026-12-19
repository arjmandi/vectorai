"""Preflight the external model with each complete book or negation passage."""

import sys
import time

import numpy as np

from src.scope_pair import check, lock, save, sha, stamp
from src.xp_data import INPUT, PARTS, SETTINGS, M, emit, read, tokenizer
from src.xp_tokens import Lines, make, probes

from .xp_source import reopen, segment_map


def path(part):
    check(part in PARTS)
    return INPUT / (part + ".npz")


def lines(part):
    row = next(r for r in read("layout") if r["part"] == part)
    f = path(part)
    check(sha(f) == row["sha"])
    with np.load(f, allow_pickle=False) as z:
        a = Lines(**z).verify()
    check(stamp(vars(a)) == row["digest"])
    return a


def run(mode):
    from transformers import AutoTokenizer

    check(mode in ("export", "verify"))
    lock(*SETTINGS, "XPROVENCE-INPUT-CODE", "XPROVENCE-SOURCE", "XPROVENCE-SPLIT")
    ref = AutoTokenizer.from_pretrained(
        str(M), local_files_only=True, use_fast=True, trust_remote_code=False
    )
    check(ref.is_fast)
    codec, segments = tokenizer(), segment_map()
    results, times = [], []
    for part in PARTS:
        items = reopen(part)
        t0 = time.perf_counter()
        batch, dropped = make(items, segments, codec)
        seconds = time.perf_counter() - t0
        count, repeat = probes(items, segments, batch, ref)
        save(path(part), vars(batch), mode)
        row = dict(
            part=part,
            questions=len(items),
            passages=batch.n,
            blocks=len(batch.doc),
            tokens=len(batch.ids),
            extra=len(batch.doc) - batch.n,
            sentences=len(batch.spans),
            uncovered_nonspace=dropped,
            min_length=int(batch.length.min()),
            max_length=int(batch.length.max()),
            checked_documents=count,
            checked_blocks=repeat,
            sha=sha(path(part)),
            digest=stamp(vars(batch)),
        )
        check(batch.n == len(items) * (5 if part.startswith("books") else 1))
        print(mode, row, flush=True)
        results.append(row)
        times.append(dict(part=part, seconds=seconds))
    emit("layout", results, mode)
    emit("layout_time_" + mode, times, "export")


if __name__ == "__main__":
    run(*sys.argv[1:])
