"""Training inputs, projection seals and replay. No held-out features or strings required."""

import numpy as np

from .data import CACHE, squad
from .guten import check
from .rowan_data import FIT, digest
from .sumac_data import table
from .tamarind import DEPTHS, HOME, POOLS, WIDTH, fingerprint, read_strings
from .tamarind_read import open_record
from .tamarind_search import center, train


def bank(part, side):
    (r,) = [q for q in table("tamarind_record") if q["part"] == part and q["side"] == side]
    return open_record(r)


def offset_labels(panels):
    y = []
    start = 0
    for n, labels in panels:
        check(n > 0 and labels.ndim == 1 and labels.dtype.kind == "i" and len(labels) > 0)
        check((labels >= 0).all() and (labels < n).all())
        y.append(start + labels)
        start += n
    return np.concatenate(y)


def ingredients():
    q, d, v, u, items, receipt = [], [], [], [], [], []
    for name in FIT:
        p = squad(name)
        check(read_strings(name) == dict(query=p.queries, doc=p.docs))
        q.append(bank(name, "query"))
        d.append(bank(name, "doc"))
        items.append((len(p.docs), p.labels.astype("i8")))
        paths = [CACHE / f"{name}-bge-{side}.npy" for side in ("queries", "docs")]
        for f, dst, len_x in zip(paths, (u, v), (len(p.queries), len(p.docs)), strict=True):
            block = np.load(f)
            check(block.shape == (len_x, WIDTH) and np.allclose(np.linalg.norm(block, axis=1), 1.0))
            dst.append(block)
        check(q[-1].shape[-2] == len(p.queries) and d[-1].shape[-2] == len(p.docs))
        receipt.append(
            dict(
                part=name,
                n=len(p.queries),
                m=len(p.docs),
                labels=fingerprint(p.labels),
                teacher_q=digest(paths[0]),
                teacher_d=digest(paths[1]),
            )
        )
    y = offset_labels(items)
    u = center(np.concatenate(u).astype("d"))[1]
    v = center(np.concatenate(v).astype("d"))[1]
    check(len(y) == len(u) == 37273 and len(v) == 8248)
    return (q, d, u, v, y), receipt


def checkpoint(depth, pool):
    check(depth in DEPTHS and pool in POOLS)
    return HOME / f"basis_{depth}_{pool}.npz"


def solve(args, depth, pool):
    q, d, u, v, y = args
    i, j = DEPTHS.index(depth), POOLS.index(pool)
    x, z = [np.concatenate([b[i, j] for b in items]).astype("d") for items in (q, d)]
    return train(x, z, u, v, y)


def hashes(params):
    return fingerprint(*(params[k] for k in sorted(params)))


def reopen(row):
    f = checkpoint(int(row["depth"]), row["pool"])
    check(f.stat().st_size == int(row["bytes"]) and digest(f) == row["sha"])
    with np.load(f) as a:
        p = dict(a)
    check(hashes(p) == row["values"] and len(p) == int(row["arrays"]))
    return p
