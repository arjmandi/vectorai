"""Convert five fixed-depth answer archives into anonymous decision types."""

import csv
import gzip
import json
from collections import Counter
from hashlib import sha256

import numpy as np

from src.channel import (
    COST,
    NAMES,
    RULES,
    SCOPES,
    Entry,
    accumulate,
    evaluate,
    pack_policy,
    task,
    verify,
    verify_file,
    zero,
)
from src.data import OUT, RESULTS, ROOT
from src.menu_bound import SCALE, amount
from src.menu_search import solve

from .common import score, write
from .recovery_panels import read, workload

DEST = OUT / "channel-actions.json.gz"


def seals():
    entries = (ROOT / "RECOVERY-TIMES.sha256").read_text().splitlines()
    actual = {p: s for s, p in (v.split() for v in entries)}
    for j in range(1, 4):
        for suffix in (".npz", ".csv", "_plan.csv"):
            path = f"results/recovery_live_part{j}" + suffix
            if sha256((ROOT / path).read_bytes()).hexdigest() != actual[path]:
                raise ArithmeticError("Wrong recorded action set")
    for h, p in [line.split() for line in (ROOT / "CHANNEL-PLAN.sha256").read_text().splitlines()]:
        if sha256((ROOT / p).read_bytes()).hexdigest() != h:
            raise ArithmeticError("Changed analysis plan")


def bucket(n):
    if n < 1:
        raise ValueError("Empty answer")
    return int(n > 4) + int(n > 12) + int(n > 24)


def ledger(data, ids, pool, order, saved, records):
    if not (
        pool.shape == order.shape == (len(ids), 8)
        and np.all(np.sort(order, axis=1) == np.arange(8))
        and np.all(np.diff(np.sort(pool, axis=1), axis=1) > 0)
        and pool.min() >= 0
        and pool.max() < len(data.docs)
        and len(set(map(int, ids))) == len(ids)
    ):
        raise ArithmeticError("Invalid candidate sets")
    rel = pool == data.labels[ids, None]
    late = rel[:, 3:].any(1)
    hard = np.take_along_axis(rel, order, axis=1)[:, 3:].any(1)
    audit = []
    for name, cost in zip(NAMES, COST, strict=True):
        x = saved[name]
        if (
            x.shape != (len(ids), 13)
            or not np.isfinite(x).all()
            or np.any(x[:, 0] != ids)
            or np.any(x[:, 8] != cost)
            or np.any(x[:, 10] < 1)
            or np.any(x[:, 10] > (cost or 8))
            or not np.all(
                x[:, [0, 1, 2, 3, 4, 6, 8, 9, 10]] == np.floor(x[:, [0, 1, 2, 3, 4, 6, 8, 9, 10]])
            )
            or np.any(x[:, 1] != pool[np.arange(len(ids)), x[:, 10].astype(int) - 1])
            or np.any(x[:, 6] != (x[:, 1] == data.labels[ids]))
            or np.any(x[:, 9] < cost)
            or (not cost and np.any(x[:, 9]))
        ):
            raise ArithmeticError("Position, prices or grade mismatch for " + name)
        for i, j, b, e, em, f1 in x[:, :6]:
            text = data.docs[int(j)]
            if not (0 <= b < e <= len(text)) or (em, f1) != score(
                text[int(b) : int(e)], data.refs[int(i)]
            ):
                raise ArithmeticError("Changed answer or invalid offset")
        row = records[name]
        values = dict(
            f1=x[:, 5].mean(),
            hit=x[:, 6].mean(),
            late=x[late, 5].mean(),
            hard=x[hard, 5].mean(),
            reads=x[:, 8].mean(),
            tokens=x[:, 9].mean(),
        )
        if any(abs(float(row[k]) - a) > 1e-10 for k, a in values.items()) or (
            int(row["late_n"]),
            int(row["hard_n"]),
        ) != (late.sum(), hard.sum()):
            raise ArithmeticError("Incorrect summaries for " + name)
        audit.append(
            dict(name=name, n=len(x), late_n=int(late.sum()), hard_n=int(hard.sum()), **values)
        )
    items = []
    blocks = []
    totals = Counter()
    for i, free in enumerate(saved["only"]):
        if i % 128 == 0:
            blocks.append(zero())
        rank = int(free[10])
        width = bucket(int(free[3] - free[2]))
        full = saved["fixed8"][i]
        loss = tuple(
            (
                amount(float(full[5])) - amount(float(saved[k][i, 5])),
                int(full[6] - saved[k][i, 6]) * SCALE,
            )
            for k in NAMES[:-1]
        )
        entry = Entry(1, rank, width, int(late[i]), int(hard[i]), loss)
        items.append(entry)
        accumulate(blocks[-1], entry.rows(), 1)
        totals[rank, width] += 1
    mismatch = int((saved["only"][:, 10] - 1 != order[:, 0]).sum())
    return items, blocks, audit, mismatch


def collect():
    seals()
    ledger_blocks = []
    counts = Counter()
    audit = []
    for job, data in read():
        source = RESULTS / f"recovery_live_{job}"
        with source.with_suffix(".csv").open() as f:
            records = {x["method"]: x for x in csv.DictReader(f)}
        with np.load(source.with_suffix(".npz"), allow_pickle=False) as inputs:
            stored = {k: inputs[k] for k in NAMES}
            pool, order = inputs["proposals"].transpose(1, 0, 2)
        ids = workload(data)[:10000]
        if len(ids) != 10000:
            raise ArithmeticError("Missing requests")
        cases, blocks, observations, mismatch = ledger(data, ids, pool, order, stored, records)
        ledger_blocks.extend(blocks)
        counts.update((z.rank, z.width, z.late, z.hard, z.delta) for z in cases)
        audit.extend(dict(panel=job, rank_discrepancies=mismatch, **v) for v in observations)
        print(job, len(cases), mismatch, len(counts), flush=True)
    histogram = [Entry(n, *key) for key, n in sorted(counts.items())]
    return histogram, ledger_blocks, audit


def analyze(cases, blocks):
    sizes = verify(cases, blocks)
    if sizes[0] != 30000 or len(blocks) != 237:
        raise ArithmeticError("Wrong panel")
    proofs = []
    report = []
    for view in SCOPES:
        for rule in RULES:
            p = task(cases, blocks, sizes, view, rule)
            check, act, prices = solve(p, reference=4)
            proof = dict(view=view, rule=rule, **pack_policy(act, prices))
            row, _ = evaluate(cases, blocks, sizes, proof)
            if row["exact"] != check.exact:
                raise ArithmeticError("Changed witness")
            print(view, rule, row["groups"], row["low"], row["high"], row["randomized"], flush=True)
            proofs.append(proof)
            report.append(row)
    data = dict(
        version=1,
        unit=SCALE,
        actions=list(NAMES),
        histogram=[z.json() for z in cases],
        blocks=blocks,
        denom=sizes,
        tests=proofs,
    )
    payload = gzip.compress(
        json.dumps(data, separators=(",", ":"), sort_keys=True).encode(), mtime=0
    )
    if verify_file(json.loads(gzip.decompress(payload)))[0] != report:
        raise ArithmeticError("Published certificate changed")
    return payload, report


def main():
    types, blocks, audit = collect()
    blob, rows = analyze(types, blocks)
    DEST.write_bytes(blob)
    write("channel_audit", audit)
    write("channel_floor", rows)
    print("verified", len(types), len(rows), len(blob), flush=True)


if __name__ == "__main__":
    main()
