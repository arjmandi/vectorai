"""Seal all 16 quotation decisions on the unmarked original pages."""

import hashlib
import sys
import time

import numpy as np

from src.data import CACHE
from src.guten import check
from src.lupine_answer import COLUMNS
from src.oregano_answer import TAGS, predict
from src.oregano_records import observed, validate
from src.sumac_data import table
from src.tarragon_stats import SIZES
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .lupine_read import stamp


def path(part):
    check(part in ("val", "eval"))
    return CACHE / f"oregano-{part}-choices.npz"


def restore(part):
    check_seals("OREGANO-" + part.upper() + "-CHOICES")
    row = table("oregano_" + part + "_choices")[0]
    f = path(part)
    check(f.stat().st_size == int(row["bytes"]) and digest(f) == row["sha"])
    with np.load(f) as z:
        check(str(z["records"]) == row["records"])
        return validate(dict(z), SIZES[part][0])


def generate(part, source=None):
    m = hashlib.sha256()
    out = []
    high = total = 0.0
    start = time.perf_counter()
    for i, records in enumerate(observed(part) if source is None else source):
        stamp(m, records[0])
        before = time.perf_counter()
        v, r = predict(records)
        total += time.perf_counter() - before
        high = max(high, r)
        out.append(v)
        if i % 500 == 0:
            print("page", i, round(time.perf_counter() - start, 3), high, flush=True)
    data = {t: np.stack([v[t] for v in out]) for t in out[0]}
    data.update(records=np.array(m.hexdigest()), tags=np.array(TAGS), columns=np.array(COLUMNS))
    return validate(data, len(out) if source is not None else SIZES[part][0]), high, total


def run(part, action):
    check(action in ("export", "verify"))
    check_seals("OREGANO-DECIDE-CODE", "OREGANO-FIELD", "OREGANO-ANSWER-PLAN", "LUPINE-READ-CODE")
    f = path(part)
    before = time.perf_counter()
    d, high, total = generate(part)
    elapsed = time.perf_counter() - before
    if action == "export":
        sha = save(f, d)
    else:
        stored = restore(part)
        check(all(np.array_equal(v, stored[k]) for k, v in d.items()))
        sha = digest(f)
    rows = [
        dict(
            part=part,
            method=tag,
            n=len(v),
            nonempty=int((v > 0).sum()),
            multiple=int((v > 1).sum()),
            components=int(v.sum()),
            balance=high,
            records=str(d["records"]),
            sha=sha,
            bytes=f.stat().st_size,
            solving=total,
            elapsed=elapsed,
        )
        for tag, v in zip(TAGS, d["sizes"].T, strict=True)
    ]
    key = f"oregano_{part}_choices"
    if action == "export":
        write(key, rows)
    for r, q in zip(table(key), rows, strict=True):
        check(all(str(v) == r[k] for k, v in q.items() if k not in ("solving", "elapsed")))
    print("verified", part, action, sha, high, round(elapsed, 3), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
