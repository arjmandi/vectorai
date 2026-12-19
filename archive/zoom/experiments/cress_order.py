"""Write read-on-demand prefixes before seeing any answer grades."""

import sys
from time import perf_counter as clock

import numpy as np

from src.cress_access import books
from src.cress_order import LIMIT, NAMES, OBJECTIVES, ORDERS, SEED, Context, batch
from src.cress_store import address, table
from src.guten import check
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def capture(records, split, number):
    rows = []
    for i, (q, archive) in enumerate(records):
        ctx = Context.make(q, [SEED, number, i])
        rows.append(batch(ctx, archive, split == "val" and i == 0))
    loc, seq, gains, meters, audit = zip(*rows, strict=True)
    total = np.array([v.shape[-1] for v in seq])
    check(np.all((total > 0) & (total <= LIMIT)))
    m = np.stack(meters)
    info = np.array(audit)
    data = dict(
        order=np.concatenate(seq, axis=2),
        gain=np.concatenate(gains, axis=2),
        path=np.concatenate(loc, axis=2),
        size=total,
        meters=m,
        names=NAMES,
    )
    check(data["order"].shape == (len(OBJECTIVES), len(ORDERS), total.sum()))
    check(data["path"].shape == data["order"].shape[:2] + (total.sum() + len(records), 3))
    stats = dict(
        questions=len(records),
        policies=len(NAMES),
        cap=LIMIT,
        purchases=int(total.sum() * len(NAMES)),
        probes=int(m[..., 0].sum()),
        copy_error=float(m[..., 1].max()),
        inputs=int(m[..., 2].sum()),
        outputs=int(m[..., 3].sum()),
        audited=int(info[:, 0].sum()),
        changes=int(info[:, 1].sum()),
        gap=info[:, 2].max(),
    )
    return data, stats


def main(split, action):
    check(split in ("val", "test") and action in ("export", "verify"))
    check_seals(
        "CRESS-KG-PLAN",
        "CRESS-CHECKS",
        "CRESS-ORDER-PLAN",
        "CRESS-ORDER-CODE",
        "CRESS-KG-CODE",
        "CRESS-ACCESS-CODE",
    )
    key = split + "_orders"
    rows = []
    started = clock()
    for i, (r, f, records) in enumerate(books(split)):
        t = clock()
        data, stats = capture(records, split, int(r["book"]))
        compute = clock() - t
        file = address(r["book"], "orders")
        if action == "verify":
            check(file.exists())
        sha = save(file, data)
        rows.append(
            dict(
                split=split,
                book=r["book"],
                forecast=f["sha"],
                **stats,
                seconds=compute,
                bytes=file.stat().st_size,
                sha=sha,
            )
        )
        print(
            "verified",
            split,
            i + 1,
            r["book"],
            stats["purchases"],
            stats["probes"],
            stats["changes"],
            round(compute, 3),
            round(clock() - started, 3),
            flush=True,
        )
    if action == "export":
        write("cress_" + key, rows)
    for x, y in zip(rows, table(key), strict=True):
        check(x.keys() == y.keys() and all(k == "seconds" or str(v) == y[k] for k, v in x.items()))
    print(
        "verified",
        split,
        action,
        len(rows),
        sum(x["audited"] for x in rows),
        sum(x["changes"] for x in rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
