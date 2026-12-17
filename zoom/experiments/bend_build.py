"""Commit every record of the continuous experiment before its first request."""

import sys
from time import perf_counter as clock

import numpy as np

from src.bend import DIM, SIZE, TRIALS, arrays, coefficients, load, save
from src.data import CACHE
from src.portrait import ensure
from src.velocity_store import check_seals
from src.voice_encoder import digest

from . import orient_build as old
from .common import write

HOME = CACHE / "bend"


def location(split, bid, method):
    ensure(split in ("val", "test") and bid.isdecimal())
    ensure(method == "curve" or method in {f"unit{k}" for k in TRIALS})
    return HOME / f"{split}-{bid}-{method}.bin"


def reopen(row):
    name = row["method"]
    path = location(row["split"], row["book"], name)
    n = int(row["n"])
    ensure(path.stat().st_size == int(row["bytes"]) and digest(path) == row["sha"])
    if name == "curve":
        b, control = load(path)
        ensure(len(b) == n)
        return b, control
    k = int(name[4:])
    a = np.fromfile(path, dtype="<f4").reshape(n, k, DIM)
    ensure(np.isfinite(a).all())
    return a


def run(split):
    check_seals(
        "VOICE-" + split.upper() + "-POSITIONS",
        "VOICE-ARRAYS",
        "ORIENT-BUILD",
        "BEND-PLAN",
        "BEND-TEST",
        "BEND-FIELD",
        "BEND-BUILD",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    records = []
    start = clock()
    for i, (bid, meta, info) in enumerate(old.manifest(split)):
        a = clock()
        chapters = old.load(split, bid, meta=meta, info=info)
        read = clock() - a
        n = len(chapters)
        for k in (0, *TRIALS):
            name = "curve" if k == 0 else f"unit{k}"
            dest = location(split, bid, name)
            a = clock()
            data = arrays(chapters) if k == 0 else coefficients(chapters, k)
            before = clock()
            if k == 0:
                save(dest, *data)
            else:
                stage = dest.with_suffix(".stage")
                data.tofile(stage)
                stage.replace(dest)
            saved = clock()
            note = dict(
                split=split,
                book=bid,
                n=n,
                units=int(meta["units"]),
                method=name,
                bytes=dest.stat().st_size,
                sha=digest(dest),
                read=read,
                compile=before - a,
                save=saved - before,
            )
            ensure(note["bytes"] == n * (SIZE if k == 0 else k * DIM * 4) <= n * SIZE)
            now = clock()
            check = reopen(note)
            verify = clock() - now
            if k == 0:
                ensure(all(np.array_equal(x, y) for x, y in zip(data, check, strict=True)))
            else:
                ensure(np.array_equal(data, check))
            records.append(dict(**note, reopen=verify))
        print(split, bid, i + 1, n, round(clock() - start, 3), flush=True)
    write(f"bend_{split}_records", records)


if __name__ == "__main__":
    ensure(sys.argv[1:] in (["val"], ["test"]))
    run(sys.argv[1])
