"""Independent score and price replay, source grading, and paired service clocks."""

import sys

import numpy as np

from src.edge_data import digest
from src.last_grade import complete
from src.last_live import Coarse, Fine
from src.neighbor import RULES, SLICE, make, ranking, score, trace
from src.neighbor_live import BILL
from src.neighbor_service import DIMS, FULL, READERS, paired, verify_cost
from src.vertex_data import load, text, titles
from src.vertex_study import verify

from .common import write
from .hop_eval import Evidence
from .last_kernel import atlas, read_record
from .neighbor_clock import check, file
from .neighbor_pilot import policy, reference
from .neighbor_read import csv_rows
from .volume_data import full, gold


def inspect(b, split, shared, active, row):
    fn = file(split, b)
    if row["source"] != digest(text(b)) or row["sha256"] != digest(fn):
        raise ValueError("Changed inputs or timing file")
    data = full(b)
    with np.load(fn, allow_pickle=False) as t:
        ids, bills, timer, q = (t[k] for k in ("ids", "bills", "times", "queries"))
    verify_cost(timer, ids, bills, data["docs"])
    ref = reference(split, b)
    earlier = load(b, "ask")[: len(q)]
    if (
        q.shape != earlier.shape
        or len(q) != int(row["requests"])
        or int(row["calls"]) != np.prod(timer.shape[:-1])
    ):
        raise ValueError("Incompatible panel")
    raw = read_record(b, split, "rate12", shared)
    rich = Fine(raw, 8)
    coarse = Coarse(read_record(b, split, "word", shared))
    audit = make(raw)
    opts = [active[m][1] for m in RULES]
    diff = {m: 0 for m in ("all", "coarse", *RULES)}
    changed_pairs = {m: 0 for m in RULES}
    for i, z in enumerate(q):
        prepared = rich.prepare(z)
        y = prepared.read(rich.all)
        rank = ranking(y)[:8]
        order = ranking(coarse.full(z))
        records = trace(audit, order[:234], prepared)
        out, cost = score(records, opts)
        expected = {"all": rank, "coarse": order[:8]}
        diff["all"] += int(not np.array_equal(rank, ref["truth"][i, :8]))
        diff["coarse"] += int(not np.array_equal(expected["coarse"], ref["first"][i, :8]))
        for name, n in FULL.items():
            block = order[:n]
            expected[name] = block[np.lexsort((block, -y[block]))[:8]]
        for j, m in enumerate(RULES):
            idx = active[m][0]
            key = READERS.index(m)
            expected[m] = out[j, SLICE[1]]
            np.testing.assert_array_equal(cost[j, 1, list(BILL)], bills[i, key])
            diff[m] += int(not np.array_equal(expected[m], ref["orders"][i, idx, SLICE[1]]))
            changed_pairs[m] += int(cost[j, 1, 1] != ref["work"][i, idx, 1, 1])
        for j, m in enumerate(READERS):
            np.testing.assert_array_equal(ids[i, j], expected[m])
    receipt = dict(
        book=b,
        requests=len(q),
        calls=int(row["calls"]),
        changed=int((q != earlier).any(axis=(1, 2)).sum()),
        drift=float(np.abs(q - earlier).max()),
        **diff,
        **{"cost_" + k: v for k, v in changed_pairs.items()},
    )
    return ids, timer, receipt


def summarize(books, hops, marks, ids, timer):
    rows = []
    for label, valid in (
        ("all", np.ones(len(books), bool)),
        ("four", hops == 4),
        ("drop37", books != 37),
    ):
        if not valid.any():
            continue
        for j, arm in enumerate(READERS):
            x = timer[:, valid, j].mean(axis=0)
            a = ids[valid, j]
            b = ids[valid, READERS.index("all")]
            exact = np.all(a == b, axis=1)
            overlap = (a[:, :, None] == b[:, None, :]).any(axis=2).mean(axis=1)
            rows.append(
                dict(
                    arm=arm,
                    subset=label,
                    n=len(x),
                    calls=2 * len(x),
                    exact=int(exact.sum()),
                    overlap=overlap.mean(),
                    complete=int(marks[valid, j, 0].sum()),
                    any=int(marks[valid, j, 1].sum()),
                    words=marks[valid, j, 2].mean(),
                    **dict(zip(DIMS, x.mean(axis=0), strict=True)),
                    p50=np.median(x[:, 0]),
                    p95=np.quantile(x[:, 0], 0.95),
                    post=(x[:, 0] - x[:, 1]).mean(),
                    first_pass=timer[0, valid, j, 0].mean(),
                    second_pass=timer[1, valid, j, 0].mean(),
                )
            )
    return rows


def main(split):
    check(split)
    verify("NEIGHBORS-PRACTICE.sha256" if split == "val" else "NEIGHBORS-TIMED.sha256")
    active, _ = policy(split)
    shared = atlas()
    tables = []
    books = []
    keys = []
    times = []
    graded = []
    levels = []
    for b, row in zip(titles(split), csv_rows(split + "_calls"), strict=True):
        if b != int(row["book"]):
            raise ValueError("Missing or repeated volume")
        ids, timer, record = inspect(b, split, shared, active, row)
        tables.append(record)
        keys.append(ids)
        times.append(timer)
        books.append(np.full(len(ids), b))
        # Development checks test the timers and reconstruction without opening labels.
        if split == "test":
            meta = Evidence(full(b), gold(b))
            levels.append(meta.hops)
            graded.append(
                np.stack([complete(ids[:, j], meta) for j in range(len(READERS))], axis=1)
            )
        print(split, b, record["calls"], record["changed"], record["live"], flush=True)
    write("neighbor_" + split + "_verification", tables)
    if split == "test":
        labels = np.concatenate(books)
        a = np.concatenate(times, axis=1)
        if len(labels) != 1953:
            raise ValueError("Missing questions")
        entries = summarize(
            labels, np.concatenate(levels), np.concatenate(graded), np.concatenate(keys), a
        )
        effects = paired(labels, a)
        write("neighbor_service", entries)
        write("neighbor_intervals", effects)
        for r in entries:
            if r["subset"] == "all":
                print(
                    r["arm"],
                    r["exact"],
                    r["complete"],
                    round(r["seconds"] * 1e3, 4),
                    round(r["fine"] * 1e3, 4),
                    flush=True,
                )
    print("verified", split, sum(r["calls"] for r in tables), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
