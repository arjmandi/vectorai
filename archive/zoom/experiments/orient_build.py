"""Write complete chapter records before loading any queries for a panel."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import CACHE
from src.orient import Source
from src.orient_compare import MODELS, design
from src.portrait import ensure
from src.velocity_store import check_seals
from src.voice_encoder import digest, normalize

from . import voice_encode as voice
from .common import write
from .reader_replay import records

HOME = CACHE / "orient"
KINDS = tuple(k for k in MODELS if k != "fixed")


def load(split, bid, pilot=None, meta=None, info=None):
    if pilot is not None:
        from .voice_write import estimate

        ensure(split == "train")
        meta = json.loads(voice.location(split, bid, "src").with_suffix(".json").read_bytes())
        src, p, u, lgt, _, _ = estimate(split, bid, voice.load(split, bid), meta, *pilot)
        c = src.cost
    else:
        ensure(split in ("val", "test") and meta["book"] == bid and meta["kind"] == "src")
        path = voice.HOME / f"{split}-{bid}-forecast.npz"
        ensure(info["book"] == bid and digest(path) == info["directions"])
        addr, p, _ = voice.load_array(voice.location(split, bid, "src"), meta)
        with np.load(voice.location(split, bid, "src")) as f, np.load(path) as a:
            ensure(np.array_equal(a["idx"], addr) and np.array_equal(a["ptr"], p))
            u = normalize(f["x"])
            c = a["cost"]
            lgt = a["logits"]
            ensure(np.max(abs(lgt)) <= 3.0)
    # Use exactly the stored half precision unit directions, renormalized in double.
    if pilot is not None:
        with np.load(voice.location(split, bid, "src")) as f:
            u = normalize(f["x"])
    return [Source(u[a:b], c[a:b], lgt[a:b]) for a, b in zip(p[:-1], p[1:], strict=True)]


def volume(split, bid, kind):
    ensure(bid.isdecimal() and split in ("val", "test") and kind in KINDS)
    return HOME / (split + "-" + bid + "-" + kind + ".bin")


def unpack(row):
    path = volume(row["split"], row["book"], row["kind"])
    ensure(path.stat().st_size == int(row["bytes"]) and digest(path) == row["sha"])
    result = np.fromfile(path, dtype="<f8").reshape(int(row["n"]), int(row["width"]))
    ensure(np.isfinite(result).all())
    return result


def pack(chapters, kind):
    v = np.stack([design(c, kind) for c in chapters]).astype("<f8")
    ensure(v.ndim == 2 and len(v) == len(chapters) and np.isfinite(v).all())
    if kind not in ("raw8", "extended"):
        ensure(v.shape[1] <= 8 * 384)
    return v


def manifest(split):
    lookup = {
        r["book"]: r
        for r in records("voice_encoding")
        if r["split"] == split and r["kind"] == "src"
    }
    items = {r["book"]: r for r in records("voice_" + split + "_cost")}
    ensure(set(lookup) == set(items) and len(items) == (19 if split == "val" else 15))
    return [(bid, lookup[bid], items[bid]) for bid in items]


def build(split):
    check_seals(
        "ORIENT-PLAN",
        "ORIENT-EQUATION",
        "ORIENT-BUILD",
        "VOICE-ARRAYS",
        "VOICE-" + split.upper() + "-POSITIONS",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    table = []
    start = clock()
    for pos, (bid, meta, info) in enumerate(manifest(split)):
        before = clock()
        chapters = load(split, bid, meta=meta, info=info)
        count = sum(len(c.u) for c in chapters)
        ensure(count == int(meta["units"]))
        loading = clock() - before
        for kind in KINDS:
            path = volume(split, bid, kind)
            a = clock()
            data = pack(chapters, kind)
            b = clock()
            stage = path.with_suffix(".stage")
            data.tofile(stage)
            stage.replace(path)
            finish = clock()
            note = dict(
                split=split,
                book=bid,
                kind=kind,
                n=len(chapters),
                units=count,
                width=data.shape[1],
                read=loading,
                compile=b - a,
                save=finish - b,
                bytes=path.stat().st_size,
                sha=digest(path),
                # u16 floats, binary64 log adjustments, 32-bit cost and unit boundaries.
                source_bytes=count * (2 * 384 + 8 + 4) + 4 * (len(chapters) + 1),
            )
            ensure(int(max(max(c.c) for c in chapters)) < 2**31 and note["bytes"] == data.nbytes)
            reopen = clock()
            ensure(np.array_equal(data, unpack(note)))
            table.append(dict(**note, reopen=clock() - reopen))
        print(split, bid, pos + 1, len(chapters), count, round(clock() - start, 3), flush=True)
    write("orient_" + split + "_records", table)


if __name__ == "__main__":
    ensure(sys.argv[1:] in (["val"], ["test"]))
    build(sys.argv[1])
