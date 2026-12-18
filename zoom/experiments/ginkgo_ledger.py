"""Grading-only archive. Recover the six-reader panel at question granularity and check every title."""

import sys

import numpy as np

from src.almond_pair import arrays
from src.almond_panel import pack
from src.caraway_stats import aggregate, group_ids, ordered
from src.data import CACHE, RESULTS
from src.guten import check
from src.sumac_data import table
from src.tarragon_stats import PANELS, SIZES
from src.tulip import digest, save
from src.velocity_store import check_seals

from .almond_history import check_source, reopen
from .almond_pair import join
from .common import write


def path(part):
    check(part in ("val", "eval"))
    return CACHE / ("ginkgo-graded-" + part + ".npz")


def inventory(part):
    check_seals(
        "GINKGO-PLAN", "GINKGO-LEDGER-CODE", "ALMOND-" + part.upper() + "-JOINT", "ALMOND-PAIR-CODE"
    )
    former = reopen(part)
    with np.load(RESULTS / ("almond_" + part + "_joint.npz")) as f:
        meta = {k: f[k] for k in ("names", "direct", "matched")}
    check(
        (len(meta["names"]), meta["direct"].sum(), (meta["direct"] & meta["matched"]).sum())
        == (2046, 1306, 856)
    )
    return meta, former[part].shape[1]


def ledger(part, n):
    titles, flags, rows = [], [], []
    for name, p, x in join(part):
        titles.append(name)
        flags.append(p)
        rows.append(x)
    body = np.stack(rows)
    check(len(titles) == SIZES[part][0] and np.isin(body, [0, 1]).all())
    print("assembled", part, body.shape, flush=True)
    full = pack(zip(titles, flags, rows, strict=True), part)
    with np.load(RESULTS / ("almond_" + part + "_joint.npz")) as f:
        for k, r in full.items():
            check(np.array_equal(r, f[k]))
    head, _, hits = arrays(body, n)
    out = dict(
        groups=group_ids(titles),
        flags=np.array(flags, bool),
        head=head,
        hits=np.packbits(hits.reshape(len(hits), -1), axis=1, bitorder="little"),
    )
    check(out["groups"].max() + 1 == SIZES[part][1])
    return out


def restore(part, x, meta, n):
    group, flags, head = x["groups"], x["flags"], x["head"]
    check(len(group) == len(flags) == len(head) == SIZES[part][0])
    count = 3 * len(meta["names"])
    bits = np.unpackbits(x["hits"], axis=1, bitorder="little")
    check(not bits[:, count:].any())
    hits = bits[:, :count].reshape(len(group), -1, 3)
    check((hits <= head[:, 3, None, None]).all() and (head[:, 0] == 1).all())
    with np.load(RESULTS / ("almond_" + part + "_joint.npz")) as f:
        for key, active in zip(
            PANELS[part], (np.ones(len(group), bool), flags, ~flags), strict=False
        ):
            tally, _, old = arrays(f[key], n)
            desired = ordered(np.column_stack([tally, old.reshape(len(tally), -1)]))
            actual = aggregate(
                group_ids(group[active]),
                np.column_stack([head[active], hits[active].reshape(int(active.sum()), -1)]),
            )
            check(np.array_equal(ordered(actual), desired))
            print("restored", part, key, len(actual), flush=True)
    return dict(groups=group, flags=flags, head=head, hits=hits, **meta)


def read(part):
    check_seals("GINKGO-" + part.upper() + "-LEDGER")
    meta, n = inventory(part)
    f = path(part)
    check(digest(f) == table("ginkgo_" + part + "_ledger")[0]["sha"])
    with np.load(f) as z:
        return restore(part, dict(z), meta, n)


def run(part, action):
    check(action in ("export", "verify", "replay"))
    meta, n = inventory(part)
    check_source(part)
    if action == "replay":
        read(part)
        return
    if action == "verify":
        check_seals("GINKGO-" + part.upper() + "-LEDGER")
    f = path(part)
    check(f.exists() or action == "export")
    y = ledger(part, n)
    sha = save(f, y)
    record = dict(
        part=part,
        n=len(y["head"]),
        titles=len(np.unique(y["groups"])),
        policies=len(meta["names"]),
        direct=int(meta["direct"].sum()),
        matched=int((meta["direct"] & meta["matched"]).sum()),
        exact=1,
        bytes=f.stat().st_size,
        sha=sha,
    )
    tag = "ginkgo_" + part + "_ledger"
    restore(part, y, meta, n)
    if action == "export":
        write(tag, [record])
    check(table(tag) == [{k: str(v) for k, v in record.items()}])
    print("verified", action, record, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
