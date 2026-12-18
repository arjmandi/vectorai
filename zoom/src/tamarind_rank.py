"""Independent search without reference passage IDs. Prior controls are read separately."""

import numpy as np

from .data import CACHE
from .guten import check
from .index import BM
from .rowan_data import digest
from .sumac_data import table
from .tamarind import DEPTHS, HOME, POOLS, fingerprint, read_strings
from .tamarind_fit import bank, reopen
from .tamarind_search import (
    LEX,
    MENU,
    NAMES,
    PAST,
    K,
    Policy,
    best,
    heads,
    normalize_scores,
    predict,
)

PARTS = ("tune", "check")


def dest(part):
    check(part in PARTS)
    return HOME / (part + "_ranking.npy")


def assess_positions(x, m):
    check(x.ndim == 2 and x.shape[1] == K and x.dtype.kind in "ui")
    check(x.min() >= 0 and x.max() < m)
    ordered = np.sort(x, axis=1)
    check((ordered[:, :-1] < ordered[:, 1:]).all())


def recorded(part):
    name = f"tamarind_{part}_ranking"
    (row,) = table(name)
    path = dest(part)
    check(path.stat().st_size == int(row["bytes"]) and digest(path) == row["sha"])
    y = np.load(path, mmap_mode="r")
    check(y.shape == (len(MENU), int(row["n"]), K) and y.dtype == np.uint16)
    checks = table(f"tamarind_{part}_columns")
    check([r["name"] for r in checks] == list(NAMES))
    for f, t in zip(y, checks, strict=True):
        check(fingerprint(f) == t["values"])
        assess_positions(f, int(row["m"]))
    return y


def one(q, d, lex, block=384):
    n, m = len(q), len(d)
    check(
        d.shape[1] == q.shape[1]
        and m <= 2**16
        and lex.shape == (n, m)
        and q.dtype == d.dtype == np.float64
    )
    ret = np.empty((len(LEX), n, K), "u2")
    for start in range(0, n, block):
        part = slice(start, start + block)
        dense = q[part] @ d.T
        ret[0, part] = best(dense)
        dense = normalize_scores(dense)
        for k, r in enumerate(LEX[1:], 1):
            ret[k, part] = best(dense + r * lex[part])
    return ret


def old(part, n, m):
    with np.load(CACHE / f"{part}-rank.npz") as f:
        for name in PAST:
            a = f[name]
            check(a.shape == (n, K))
            assess_positions(a, m)
            yield "past_" + name, a.astype("u2")


def student(part, lex):
    q, d = [bank(part, s) for s in ("query", "doc")]
    rows = table("tamarind_fit")
    check([(int(r["depth"]), r["pool"]) for r in rows] == [(u, v) for u in DEPTHS for v in POOLS])
    for row in rows:
        layer, pool = int(row["depth"]), row["pool"]
        i, j = DEPTHS.index(layer), POOLS.index(pool)
        x, z = q[i, j].astype("d"), d[i, j].astype("d")
        check(lex.shape == (len(x), len(z)))
        state = reopen(row)
        for expected, (head, a, b) in zip(heads(), predict(state, x, z), strict=True):
            check(expected == head)
            for w, y in zip(LEX, one(a, b, lex), strict=True):
                yield Policy(layer, pool, head, w).name, y


def execute(part, save):
    p = dest(part)
    data = read_strings(part)
    n, m = len(data["query"]), len(data["doc"])
    check(K < m < 2**16)
    if save:
        check(not p.exists())
        y = np.lib.format.open_memmap(p, mode="w+", dtype="u2", shape=(len(MENU), n, K))
    else:
        y = recorded(part)
    words = BM(data["doc"])
    lex = normalize_scores(words.score(data["query"]).astype("d"))
    rows = []
    for group in (old(part, n, m), student(part, lex)):
        for name, a in group:
            k = len(rows)
            check(name == NAMES[k] and a.shape == (n, K))
            assess_positions(a, m)
            if save:
                y[k] = a
            else:
                check(np.array_equal(a, y[k]), "Different re-executed ranking " + name)
            rows.append(dict(name=name, values=fingerprint(a)))
            if (k + 1) % 21 == 6:
                print(part, "export" if save else "verify", k + 1, len(MENU), name, flush=True)
    check(len(rows) == len(MENU))
    if save:
        y.flush()
    info = dict(
        part=part,
        n=n,
        m=m,
        count=len(rows),
        sparse=fingerprint(lex),
        previous=digest(CACHE / f"{part}-rank.npz"),
        bytes=p.stat().st_size,
        sha=digest(p),
    )
    return dict(columns=rows, ranking=[info])
