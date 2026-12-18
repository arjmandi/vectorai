"""Read all unmarked books, with independent checks of word features and addresses."""

import csv
import json
import sys
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.folio_run import device
from src.guten import check
from src.heather_bank import HOME, ROOT
from src.heather_device import context, fields, reduce, suffix
from src.heather_probe import inputs, read
from src.heather_store import (
    agreement,
    combine,
    encode,
    measures,
    path,
    report,
    stream_sha,
    summary,
    unpack,
)
from src.tulip import digest, save
from src.velocity_store import check_seals

PINS = (
    "HEATHER-PLAN",
    "HEATHER-INPUTS",
    "HEATHER-PILOT-PLAN",
    "HEATHER-PILOT-RESULT",
    "HEATHER-BANK-CORE",
    "HEATHER-BANK-CODE",
    "HEATHER-FLOW-CORE",
    "HEATHER-DEVICE-CORE",
    "HEATHER-PILOT-CORE",
    "HEATHER-PILOT-CODE",
    "HEATHER-READ-PLAN",
    "HEATHER-READ-CORE",
    "HEATHER-READ-CODE",
)


def tick():
    mx.synchronize()
    return clock()


def selected(row, bank):
    # Same draw with Python and NumPy versions used to inspect the data.
    k = int(row["seed"][:16], 16) % bank.ranks.size
    i, j = divmod(k, bank.ranks.shape[1])
    pos = int(np.searchsorted(bank.keys, bank.ranks[i, j]))
    check((i, j) in bank.association(pos))
    return i, j, pos


def output(x, valid, z):
    result = fields(valid.law, z.law)
    return reduce(x, result)


def one(net, row, bank, stage, pin, loading):
    book = int(row["book"])
    depth = int(row["depth"])
    f = path(book, depth)
    begin = tick()
    chosen = selected(row, bank)
    code = {}
    costs = np.zeros(5)
    scores = {}
    sums = []
    audit = None
    prefix_tokens = 0
    source_tokens = 0
    requests = 0
    last = len(bank.ending)
    for j in range(len(bank.keys)):
        x = bank.prefix(j)
        start = tick()
        cache = context(net, x.ids)
        post = tick()
        base = suffix(net, x, cache, bank.task(0), bank.ending)
        done = tick()
        costs[:2] += np.array([post - start, done - post])
        prefix_tokens += len(x.ids)
        source_tokens += len(x.token)
        for q, r in bank.association(j):
            t = bank.task(q + 1)
            requests += len(t)
            link = tick()
            now = suffix(net, x, cache, t, bank.ending)
            middle = tick()
            raw = output(x, now, base)
            solve = tick()
            v = encode(raw)
            check((q, r) not in code)
            code[q, r] = v
            sums.append(agreement(raw, v))
            scores[q, r] = measures(raw, v, len(x.token))
            if (q, r, j) == chosen:
                audit = stream_sha([raw])
            costs[2:] += np.array([middle - link, solve - middle, tick() - solve])
            del now
        del base, cache
        if (j + 1) % 64 == 0:
            print(
                "prefix",
                book,
                j + 1,
                len(bank.keys),
                len(code),
                round(tick() - begin, 3),
                flush=True,
            )
    check(audit and prefix_tokens == len(bank.inputs))
    close = tick()
    store = combine(bank, code)
    h = save(f, store.tables())
    stored = unpack(f, bank, h)
    check(stream_sha(stored.tables().values()) == stream_sha(store.tables().values()))
    end = tick()
    words = len(store.code) - bank.ranks.size
    nf = len(bank.keys) * len(bank.task(0))
    nh = (len(bank.keys) + bank.ranks.size) * last
    return dict(
        part=stage,
        book=book,
        depth=depth,
        n=len(bank.ranks),
        pairs=bank.ranks.size,
        unique=len(bank.keys),
        words=words,
        source_tokens=source_tokens,
        prefix=prefix_tokens,
        fixed=nf,
        questions=requests,
        ending=nh,
        all_tokens=prefix_tokens + nf + requests + nh,
        **summary(sums),
        **report(scores, bank.ranks.shape),
        **{
            k: float(v)
            for k, v in zip(
                ("prefill_s", "fixed_s", "request_s", "field_s", "cast_s"), costs, strict=True
            )
        },
        close_s=end - close,
        elapsed_s=end - begin,
        load_s=loading,
        peak=mx.get_peak_memory(),
        chosen_q=chosen[0],
        chosen_rank=chosen[1] + 1,
        chosen_address=int(bank.keys[chosen[2]]),
        raw=audit,
        input=row["input"],
        seed=row["seed"],
        received=row["sha"],
        pin=pin,
        sha=h,
        bytes=f.stat().st_size,
    )


def repeat(net, row, bank, data):
    f = path(row["book"], row["depth"])
    begin = tick()
    t = unpack(f, bank, data["sha"])
    q, r, j = selected(row, bank)
    check(
        (q, r + 1, int(bank.keys[j]))
        == (int(data["chosen_q"]), int(data["chosen_rank"]), int(data["chosen_address"]))
    )
    x = bank.prefix(j)
    start = tick()
    cache = context(net, x.ids)
    a = suffix(net, x, cache, bank.task(q + 1), bank.ending)
    b = suffix(net, x, cache, bank.task(0), bank.ending)
    raw = output(x, a, b)
    out = stream_sha([raw])
    check(out == data["raw"])
    check(np.array_equal(encode(raw), t.code[t.part(q, r)]))
    end = tick()
    return dict(
        book=int(row["book"]),
        q=q,
        rank=r + 1,
        source=int(bank.keys[j]),
        prefix=len(x.ids),
        words=x.count,
        raw=out,
        values=raw.size,
        exact=1,
        open_s=start - begin,
        model_s=end - start,
    )


def write(name, rows, export):
    f = ROOT / "results" / ("heather_" + name + ".csv")
    if export:
        with f.open("w", newline="") as g:
            w = csv.DictWriter(g, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    with f.open() as g:
        check(list(csv.DictReader(g)) == [{k: str(v) for k, v in row.items()} for row in rows])


def validate(row, data, pin, bank):
    f = path(row["book"], row["depth"])
    check(data["part"] == row["part"] and int(row["book"]) == int(data["book"]))
    check(int(row["depth"]) == int(data["depth"]) and data["pin"] == pin)
    check(
        row["input"] == data["input"]
        and row["sha"] == data["received"]
        and row["seed"] == data["seed"]
    )
    check(f.stat().st_size == int(data["bytes"]) and digest(f) == data["sha"])
    check(int(data["pairs"]) == bank.ranks.size and int(data["prefix"]) == len(bank.inputs))
    check(
        int(data["words"])
        == sum(bank.prefix(j).count * len(bank.association(j)) for j in range(len(bank.keys)))
    )
    check(
        int(data["questions"])
        == sum(map(len, [bank.task(i + 1) for i in range(len(bank.ranks))])) * bank.ranks.shape[1]
    )
    check(all(np.isfinite(float(v)) and float(v) >= 0 for k, v in data.items() if k.endswith("_s")))
    check(
        sum(
            float(data[k + "_s"]) for k in ("prefill", "fixed", "request", "field", "cast", "close")
        )
        <= float(data["elapsed_s"]) + 1e-6
    )


def run(stage, act):
    check(act in ("capture", "repeat") and stage in ("train", "val", "test"))
    pins = (*PINS, "HEATHER-" + stage.upper() + "-PACK")
    check_seals(*pins)
    pin = stream_sha(
        [np.frombuffer((ROOT / (s + ".sha256")).read_bytes(), dtype="u1") for s in pins]
    )
    if act == "repeat":
        check_seals("HEATHER-" + stage.upper() + "-READ")
    tasks = read(stage)
    check(len(tasks) == dict(train=24, val=16, test=60)[stage])
    net, loading = device()
    mx.set_cache_limit(160 * 1024**2)
    print("loaded", stage, act, mx.__version__, loading, pin, flush=True)
    receipts = []
    samples = []
    start = tick()
    for i, row in enumerate(tasks):
        bank = inputs(stage, row)
        f = HOME / f"{stage}_{row['book']}_{row['depth']}.json"
        if not f.exists():
            check(act == "capture")
            entry = one(net, row, bank, stage, pin, loading)
            pending = f.with_suffix(".part")
            pending.write_text(json.dumps(entry, allow_nan=False) + "\n")
            pending.replace(f)
        data = json.loads(f.read_text())
        validate(row, data, pin, bank)
        receipts.append(data)
        if act == "repeat":
            samples.append(repeat(net, row, bank, data))
        print(
            stage,
            act,
            i + 1,
            data["book"],
            data["pairs"],
            data["words"],
            data["bytes"],
            round(data["elapsed_s"], 3),
            round(tick() - start, 3),
            flush=True,
        )
    write(stage + "_read", receipts, act == "capture")
    if act == "repeat":
        write(stage + "_repeat", samples, True)
    print("done", stage, act, len(tasks), round(tick() - start, 3), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
