"""Serialize word-level measurements to a private per-book array. Public numeric diagnostics."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.magnolia_device import Memory
from src.magnolia_record import ORDER, WIDTH, pack, read_batch, schedule
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .azalea_inputs import inventory
from .common import write
from .guten_data import require
from .magnolia_inputs import MODEL, STORE, build, tokenizer
from .rooted_data import tab


def file(m):
    return STORE / (m["book"] + ".npz")


def read(m, r):
    p = file(m)
    require(
        r["book"] == m["book"]
        and r["split"] == m["split"]
        and r["input"] == m["input"]
        and digest(p) == r["sha"]
    )
    with np.load(p) as data:
        out = dict(data)
    require(out["words"].shape == (int(r["words"]), WIDTH) and out["words"].dtype == np.float16)
    require(
        np.array_equal(out["hi"] - out["lo"], np.diff(out["ptr"]))
        and out["ptr"][-1] == len(out["words"])
    )
    require(out["offset"][-1] == len(out["full"]) == len(out["base"]) == int(r["teacher"]))
    return out


def capture(net, m, r, t, raw):
    f = file(m)
    memo = f.with_suffix(".json")
    if memo.exists():
        record, estimates = json.loads(memo.read_bytes())
        read(m, record)
        require(
            all(raw[k] == str(record[k]) for k in raw)
            and record["order"] == ORDER
            and len(estimates) == 240
        )
        return record, estimates
    start = clock()
    calls, meta, keep = build(m, r, t)
    require(raw == {k: str(v) for k, v in meta.items()})
    result = []
    info = []
    costs = []
    for work in schedule(calls):
        values, errors, bill = read_batch(net, work)
        result += values
        info += errors
        costs.append(bill)
    out = pack(calls, keep, result)
    tmp = f.with_suffix(".staged.npz")
    np.savez(tmp, **out)
    tmp.replace(f)
    row = dict(
        **meta,
        order=ORDER,
        batches=len(costs),
        seconds=clock() - start,
        bytes=f.stat().st_size,
        sha=digest(f),
    )
    for k in costs[0]:
        fn = max if k in ("err", "blocked", "norm") else sum
        row["paid_" + k] = fn(b[k] for b in costs)
    samples = [dict(book=m["book"], **a) for a in sorted(info, key=lambda z: z["index"])]
    require(len(samples) == 240 and [j["index"] for j in samples] == list(range(240)))
    test = read(m, row)
    require(all(np.array_equal(v, test[k]) for k, v in out.items()))
    temp = memo.with_suffix(".stage")
    temp.write_text(json.dumps((row, samples), allow_nan=False, default=lambda f: f.item()))
    temp.replace(memo)
    return json.loads(memo.read_bytes())


def run(split):
    check_seals(
        "MAGNOLIA-PLAN",
        "MAGNOLIA-RECORD",
        "MAGNOLIA-INPUT-CODE",
        "MAGNOLIA-INPUTS",
        "MAGNOLIA-CHECKS",
        "MAGNOLIA-DEVICE",
        "MAGNOLIA-READ-CODE",
    )
    STORE.mkdir(exist_ok=True, parents=True)
    meta, receipts = inventory()
    t = tokenizer()
    net = Memory.load(MODEL)
    captures = []
    ans = []
    for m, raw in zip(meta, tab("magnolia_inputs"), strict=True):
        if m["split"] != split:
            continue
        row, logs = capture(net, m, receipts[m["book"]], t, raw)
        captures.append(row)
        ans.extend(logs)
        print(
            split,
            len(captures),
            row["book"],
            round(row["seconds"], 2),
            round(max(g["residual"] for g in logs), 5),
            row["bytes"],
            flush=True,
        )
    require(
        len(captures) == dict(train=24, val=16, test=60)[split] and len(ans) == len(captures) * 240
    )
    write("magnolia_" + split + "_capture", captures)
    write("magnolia_" + split + "_quality", ans)
    print(
        split,
        "verified",
        len(captures),
        len(ans),
        sum(x["bytes"] for x in captures),
        sum(x["seconds"] for x in captures),
    )


if __name__ == "__main__":
    run(sys.argv[1])
