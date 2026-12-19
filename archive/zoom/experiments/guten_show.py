"""Commit every displayed word address before any validation or test grading."""

import hashlib
import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.guten import check
from src.guten_display import DIRECT, FORECASTS, BookViews, encode
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import catalog
from .guten_forecast import load, profiles
from .reader_replay import records

CHOICE = OUT / "guten-choice.json"


def access(split):
    check(split in ("val", "test"))
    check_seals(
        "GUTEN-DISPLAY-PLAN",
        "GUTEN-BANK",
        "GUTEN-DIRECT",
        "GUTEN-DISPLAY",
        "GUTEN-" + split.upper() + "-FORECASTS",
    )
    if split == "val":
        return None
    check_seals("GUTEN-SELECTION")
    pair = json.loads(CHOICE.read_bytes())
    check(pair["plan"] in FORECASTS and pair["direct"] in DIRECT)
    return pair["plan"]


def path(split):
    check(split in ("val", "test"))
    return OUT / f"guten-{split}-views.npz"


def address_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<i4").tobytes()).hexdigest()


def read(split):
    active = access(split)
    check_seals("GUTEN-" + split.upper() + "-VIEWS")
    tag = "guten_" + split + "_"
    commits = records(tag + "commits")
    got = {}
    with np.load(path(split)) as f:
        check(set(f.files) == {"books", "methods", "starts", "gain"})
        methods = tuple(f["methods"].tolist())
        inputs = zip(catalog(split), commits, f["books"], f["starts"], f["gain"], strict=True)
        for m, r, b, x, y in inputs:
            check(m["book"] == r["book"] == str(b) and r["input"] == m["input"])
            check(address_hash(x) == r["views"] and r["n"] == str(len(x)) == m["questions"])
            check(len(methods) == int(r["methods"]))
            got[m["book"]] = BookViews(methods, x, y).audit(int(m["words"]), active)
    return got


def main(split):
    active = access(split)
    table = profiles()
    tag = "guten_" + split + "_"
    check(not path(split).exists() and not (RESULTS / (tag + "commits.csv")).exists())
    stamps = records(tag + "forecasts")
    views = []
    rewards = []
    rows = []
    for m, c in zip(catalog(split), stamps, strict=True):
        z, info = load(m)
        check({k: str(v) for k, v in info["book"].items()} == c)
        t0 = clock()
        a = encode(z, int(m["words"]), table, active)
        sec = clock() - t0
        views.append(a.starts)
        rewards.append(a.gain)
        rows.append(
            dict(
                book=m["book"],
                n=len(a.starts),
                methods=len(a.methods),
                input=m["input"],
                observations=c["sha"],
                views=address_hash(a.starts),
                seconds=sec,
            )
        )
        print(split, m["book"], len(rows), a.starts.shape, round(sec, 3), flush=True)
    file = path(split)
    with file.open("xb") as h:
        np.savez_compressed(
            h,
            books=np.array([int(r["book"]) for r in rows]),
            methods=np.array(a.methods),
            starts=np.stack(views),
            gain=np.stack(rewards),
        )
    with np.load(file) as h:
        check(
            np.array_equal(h["starts"], np.stack(views))
            and np.array_equal(h["gain"], np.stack(rewards))
        )
    write(tag + "commits", rows)
    print("sealed", file.name, len(rows), len(a.methods), digest(file), file.stat().st_size)


if __name__ == "__main__":
    check(len(sys.argv) == 2)
    main(sys.argv[1])
