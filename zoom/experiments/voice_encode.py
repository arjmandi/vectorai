"""Build the separate writer vocabulary. Only fitting volumes have a label cache."""

import json
import sys
from hashlib import sha256
from time import perf_counter as clock

import numpy as np

from src.data import CACHE
from src.portrait import ensure
from src.velocity_store import check_seals
from src.voice_encoder import Encoder, digest, normalize

from .common import write
from .reader_replay import records
from .story_data import load

HOME = CACHE / "voice"
MODEL = CACHE / "bge"


def books(split):
    if split == "train":
        return [(r["book"], int(r["chapters"]), "") for r in records("address_data")]
    ensure(split in ("val", "test"))
    return [
        (r["book"], int(r["chapters"]), r["source"])
        for r in records("emphasis_cost")
        if r["split"] == split
    ]


def positions(ed):
    ranges = [(a, b) for a, b, yes in ed.ranges if yes]
    ensure(len(ranges) > 1 and all(a < b for a, b in ranges))
    ptr = np.r_[0, np.cumsum([b - a for a, b in ranges])].astype("i")
    index = np.concatenate([np.arange(a, b) for a, b in ranges]).astype("i")
    ensure((np.diff(index) > 0).all() and len(index) == ptr[-1])
    return index, ptr


def accounts(split, bid, count):
    ensure(split == "train")
    from .story_data import targets

    rows = targets(split, bid)["chapters"]
    ensure(len(rows) == count and all(rows))
    ptr = np.r_[0, np.cumsum(list(map(len, rows)))].astype("i")
    return [v for group in rows for v in group], ptr


def location(split, bid, kind):
    ensure(
        split in ("train", "val", "test")
        and bid.isdecimal()
        and (kind == "src" or (split == "train" and kind == "ref"))
    )
    return HOME / (split + "-" + bid + "-" + kind + ".npz")


def inventory(folder):
    return sha256(json.dumps(folder, sort_keys=True).encode()).hexdigest()


def load_array(path, meta):
    ensure(path.stat().st_size == int(meta["bytes"]) and digest(path) == meta["sha"])
    with np.load(path) as f:
        x = f["x"]
        addr = f["addr"]
        ptr = f["ptr"]
    ensure(
        x.shape == (int(meta["units"]), 384)
        and x.dtype == np.dtype("f2")
        and len(x) == len(addr)
        and len(ptr) == int(meta["chapters"]) + 1
        and ptr[0] == 0
        and ptr[-1] == len(x)
        and (np.diff(ptr) > 0).all()
        and (np.diff(addr) > 0).all()
        and (abs(np.linalg.norm(x.astype("f"), axis=1) - 1) < 0.001).all()
    )
    return addr, ptr, normalize(x).astype("f")


def store(split, bid, kind, account, addr, ptr, model, method, pilot=False):
    path = location(split, bid, kind)
    key = sha256(
        json.dumps(account, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    note = dict(
        split=split,
        book=bid,
        kind=kind,
        model=model,
        source=key,
        units=len(addr),
        chapters=len(ptr) - 1,
        words=sum(len(v.split()) for v in account),
    )
    meta = path.with_suffix(".json")
    if meta.exists() and not pilot:
        info = json.loads(meta.read_bytes())
        ensure(all(info[k] == v for k, v in note.items()))
        a, p, _ = load_array(path, info)
        ensure(np.array_equal(a, addr) and np.array_equal(p, ptr))
        return info
    start = clock()
    x, details = method(account)
    finish = clock()
    ensure(len(x) == len(account) == len(addr) and len(x) == ptr[-1])
    if pilot:
        return dict(
            **note,
            **details,
            seconds=finish - start,
            bytes=x.nbytes,
            sha=sha256(x.tobytes()).hexdigest(),
        )
    tmp = path.with_suffix(".stage.npz")
    np.savez(tmp, x=x, addr=addr, ptr=ptr)
    tmp.replace(path)
    out = dict(
        **note, **details, seconds=finish - start, bytes=path.stat().st_size, sha=digest(path)
    )
    a, p, _ = load_array(path, out)
    ensure(np.array_equal(a, addr) and np.array_equal(p, ptr))
    stage = meta.with_suffix(".stage")
    stage.write_text(json.dumps(out))
    stage.replace(meta)
    return out


def main(name):
    check_seals("VOICE-PLAN", "VOICE-ENCODER", "EMPHASIS-MASKS", "DISTINCTION-DATA")
    HOME.mkdir(exist_ok=True, parents=True)
    t = clock()
    model = Encoder(MODEL)
    info = inventory(model.files)
    print("model", info, round(clock() - t, 3), flush=True)
    pilot = name == "pilot"
    splits = ("train",) if pilot else ("train", "val", "test")
    table = []
    for part in splits:
        stream = books(part)
        ensure(len(stream) == dict(train=128, val=19, test=15)[part])
        for i, (bid, chapters, source) in enumerate(stream):
            ed = load(part, bid)
            ensure(not source or source == sha256(ed.text.encode()).hexdigest())
            addr, ptr = positions(ed)
            ensure(len(ptr) == chapters + 1)
            units = ed.units()
            rows = [units[k] for k in addr]
            hit = store(part, bid, "src", rows, addr, ptr, info, model, pilot)
            table.append(hit)
            if part == "train":
                refs, cuts = accounts(part, bid, chapters)
                ref = store(
                    part,
                    bid,
                    "ref",
                    refs,
                    np.arange(len(refs), dtype="i"),
                    cuts,
                    info,
                    model,
                    pilot,
                )
                table.append(ref)
            print(
                part,
                bid,
                i + 1,
                len(addr),
                hit["pieces"],
                round(hit["seconds"], 3),
                round(clock() - t, 3),
                flush=True,
            )
            if pilot and i == 1:
                return
    ensure(len(table) == 290 and sum(r["units"] for r in table if r["kind"] == "ref") == 7623)
    write(
        "voice_weights",
        [
            dict(name=k, sha=h, bytes=(MODEL / k).stat().st_size, model=info)
            for k, h in model.files.items()
        ],
    )
    write("voice_encoding", table)
    print("verified", len(table), round(clock() - t, 3), flush=True)


if __name__ == "__main__":
    ensure(sys.argv[1:] in (["run"], ["pilot"]))
    main(sys.argv[1])
