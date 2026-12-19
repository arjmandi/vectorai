"""Construct each unmarked address inventory twice and test the earlier pointer vocabulary."""

import hashlib
import sys
import time

import numpy as np

from src.guten import check
from src.kapok import SIZES, Bank, aligned
from src.kapok_bank import HOME, chunks, combine, path, split
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .jute_collect import reopen
from .lupine_read import stamp


def make(part, source):
    prev = None if part == "fit" else reopen(part)
    for i, (p, readers, roles) in enumerate(aligned(part)):
        stamp(source, p)
        b = Bank.make(p, readers, roles)
        if prev is not None:
            b.verify(prev, i)
        yield b
    if prev is not None:
        check(source.hexdigest() == str(prev["records"]))


def run(part, act):
    check(part in SIZES and act in ("export", "verify"))
    check_seals(
        "KAPOK-PLAN",
        "KAPOK-BANK-PLAN",
        "KAPOK-CORE",
        "KAPOK-CAPTURE-CODE",
        "JUTE-CORE",
        "JUTE-COLLECT-CODE",
        "OREGANO-FIELD",
        "OREGANO-READ-CODE",
    )
    if act == "verify":
        check_seals("KAPOK-" + part.upper() + "-BANK")
    name = "kapok_" + part + "_bank"
    HOME.mkdir(parents=True, exist_ok=True)
    records = []
    n = 0
    start = time.perf_counter()
    source = hashlib.sha256()
    for block, rows in enumerate(chunks(make(part, source))):
        x = combine(rows)
        f = path(part, block)
        check(act == "export" or f.exists())
        sha = save(f, x)
        with np.load(f) as z:
            for a, b in zip(rows, split(dict(z)), strict=True):
                check(all(np.array_equal(v, b.arrays()[k]) for k, v in a.arrays().items()))
        vote = x["vote"]
        nprop = np.bitwise_count(vote).sum(axis=(1, 2))
        windows = np.bitwise_count(x["support"])
        net = vote.any(1).sum(1)
        check((nprop > 0).all() and (net >= 1).all() and (windows >= 1).all())
        v = dict(
            part=part,
            block=block,
            offset=n,
            pages=len(rows),
            empty=int(np.sum(np.diff(x["ptr"]) == 0)),
            mentions=int(nprop.sum()),
            distinct=len(nprop),
            witnesses=int(windows.sum()),
            near=int((x["counts"] == 1).sum()),
            duplicate=int((nprop > 1).sum()),
            several=int((windows > 1).sum()),
            multi_reader=int((net > 1).sum()),
            top=int(np.diff(x["ptr"]).max()),
            bytes=f.stat().st_size,
            sha=sha,
            inputs=source.hexdigest(),
        )
        records.append(v)
        n += len(rows)
        print(
            part,
            act,
            n,
            v["distinct"],
            v["top"],
            v["bytes"],
            round(time.perf_counter() - start, 2),
            flush=True,
        )
    check(n == SIZES[part])
    if act == "export":
        write(name, records)
    check(table(name) == [{k: str(v) for k, v in r.items()} for r in records])
    print("verified", part, n, source.hexdigest(), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
