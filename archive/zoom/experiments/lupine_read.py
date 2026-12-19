"""Lock all endpoint decisions without any labels or answer keys."""

import hashlib
import sys
import time
from itertools import batched

import numpy as np

from src.data import CACHE
from src.guten import check
from src.lupine_answer import COLUMNS, TAGS, models, predict, validate
from src.lupine_inputs import samples
from src.sumac_data import table
from src.tarragon_stats import SIZES
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write


def stamp(m, p):
    m.update(f"{p.shard}:{p.j}:{len(p.ids)}\n".encode())
    m.update(p.s["question"].encode())
    m.update(np.asarray(p.ids, "<i8").tobytes())


def path(part):
    check(part in ("val", "eval"))
    return CACHE / ("lupine-" + part + "-reads.npz")


def restore(part):
    check_seals("LUPINE-" + part.upper() + "-READ")
    r = table(f"lupine_{part}_reads")[0]
    f = path(part)
    check(r["sha"] == digest(f))
    with np.load(f) as z:
        check(str(z["records"]) == r["records"])
        return validate(dict(z), SIZES[part][0])


def generate(part):
    m = hashlib.sha256()
    coefs = models()
    checks = 0.0
    ys = []
    start = time.perf_counter()
    for i, group in enumerate(batched(samples(part), 32)):
        for p, _, _ in group:
            stamp(m, p)
        d, high = predict(group, coefs)
        ys.append(d)
        checks = max(checks, high)
        if i % 24 == 0:
            print("processed", part, i, round(time.perf_counter() - start, 2), flush=True)
    data = {t: np.concatenate([a[t] for a in ys]) for t in ys[0]}
    data.update(records=np.array(m.hexdigest()), tags=np.array(TAGS), columns=np.array(COLUMNS))
    return validate(data, SIZES[part][0]), checks


def run(part, action):
    check(action in ("export", "verify"))
    check_seals("LUPINE-ANSWER", "LUPINE-READ-CODE")
    f = path(part)
    if action != "export":
        check_seals("LUPINE-" + part.upper() + "-READ")
        check(f.exists())
    d, err = generate(part)
    sha = save(f, d)
    rows = [
        dict(
            part=part,
            method=tag,
            n=len(v),
            nonempty=int((v > 0).sum()),
            multiple=int((v > 1).sum()),
            components=int(v.sum()),
            balance=err,
            records=str(d["records"]),
            sha=sha,
        )
        for tag, v in zip(TAGS, d["sizes"].T, strict=True)
    ]
    key = f"lupine_{part}_reads"
    if action == "export":
        write(key, rows)
    check(table(key) == [{k: str(v) for k, v in row.items()} for row in rows])
    print("verified", part, action, sha, err, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
