"""Measure each of the prescribed cells, pairs and triples. No labels or old fitted responses."""

import json
import sys
from time import perf_counter as clock

import numpy as np
from tokenizers import Tokenizer

from src.azalea import encode
from src.azalea_scope import Guard
from src.data import CACHE
from src.gardenia_read import batches, geometry, issue
from src.guten import Shelf, check
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .azalea_inputs import inventory
from .common import write
from .guten_capture import load
from .guten_data import inputs

HOME = CACHE / "gardenia"


def file(m):
    return HOME / (m["book"] + ".npz")


def record(m, r):
    f = file(m)
    check(m["book"] == r["book"] and m["input"] == r["input"] and digest(f) == r["sha"])
    with np.load(f) as z:
        a = dict(z)
    check(int(a["ptr"][-1]) == len(a["value"]) == int(r["calls"]))
    check(np.isfinite(a["value"]).all() and np.array_equal(a["intervals"], a["limits"][a["pairs"]]))
    return a


def capture(m, r, net, t, test=False):
    f = file(m)
    memo = f.with_suffix(".json")
    if memo.exists():
        row = json.loads(memo.read_bytes())
        check(
            row["source"] == r["sha"]
            and row["models"] == r["models"]
            and bool(row["audit"]) == test
        )
        record(m, row)
        return row
    start = clock()
    book = inputs(m)
    signature, d = load(m, r["models"])
    check(signature["book"]["sha"] == r["sha"])
    shelf = Shelf.build(book.chunks)
    g = Guard.from_shelf(shelf)
    z = geometry(shelf, g, d)
    work, seq = issue(shelf, book.questions, z, t)
    vals = np.full(len(work), np.nan, dtype="f")
    sized = np.asarray([c.length for c in work], "i")
    prep = clock() - start
    forward = 0.0
    packed = count = 0
    for part in batches(work):
        params = encode(part, net.pad)
        ids = [a.at for a in part]
        check(np.isnan(vals[ids]).all())
        count += 1
        packed += int(params[0].size)
        tic = clock()
        vals[ids] = net.run(*params, fields=False)
        forward += clock() - tic
    check(np.isfinite(vals).all())
    z.update(value=vals, tokens=sized)
    actual = clock() - start
    extra = 0.0
    audit = []
    if test:
        tic = clock()
        for j in np.argsort(sized, kind="stable")[np.linspace(0, len(sized) - 1, 12, dtype=int)]:
            v = net.run(*encode([work[j]], net.pad), fields=False)
            audit.append(abs(float(v[0]) - float(vals[j])))
        extra = clock() - tic
    tmp = f.with_suffix(".stage.npz")
    np.savez_compressed(tmp, **z)
    tmp.replace(f)
    row = dict(
        split=m["split"],
        book=m["book"],
        input=m["input"],
        source=r["sha"],
        models=r["models"],
        prompts=seq,
        questions=len(book.questions),
        calls=len(work),
        words=int(np.diff(z["intervals"]).sum()),
        single=int((np.diff(z["pairs"]) == 1).sum()),
        double=int((np.diff(z["pairs"]) == 2).sum()),
        triple=int((np.diff(z["pairs"]) == 3).sum()),
        tokens=int(sized.sum()),
        max_tokens=int(sized.max()),
        long=int((sized > 512).sum()),
        padded=packed,
        batches=count,
        forward=forward,
        seconds=actual,
        setup=prep,
        audit=len(audit),
        difference=max(audit, default=0.0),
        extra=extra,
        bytes=f.stat().st_size,
        sha=digest(f),
    )
    loaded = record(m, row)
    check(set(z) == set(loaded) and all(np.array_equal(loaded[k], v) for k, v in z.items()))
    tmp = memo.with_suffix(".stage.json")
    tmp.write_text(json.dumps(row, allow_nan=False))
    tmp.replace(memo)
    return row


def main(split):
    import torch

    from src.azalea_device import Reader

    check_seals(
        "GARDENIA-PLAN",
        "GARDENIA-CHECKS",
        "GARDENIA-READ",
        "GARDENIA-READ-CODE",
        "GARDENIA-CHECK-CODE",
        "AZALEA-CORE",
        "AZALEA-SCOPE-CODE",
        "GUTEN-DATA",
        "GUTEN-OBSERVATIONS",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    metadata, receipts = inventory()
    t = Tokenizer.from_file(str(CACHE / "ettin" / "tokenizer.json"))
    t.no_padding()
    t.no_truncation()
    net = Reader.open(CACHE / "ettin")
    output = []
    with torch.inference_mode():
        for m in metadata:
            if m["split"] != split:
                continue
            row = capture(m, receipts[m["book"]], net, t, not output and split == "train")
            output.append(row)
            print(
                split,
                len(output),
                row["book"],
                row["calls"],
                row["tokens"],
                round(row["seconds"], 2),
                row["difference"],
                flush=True,
            )
    check(len(output) == {"train": 24, "val": 16, "test": 60}[split])
    write("gardenia_" + split + "_capture", output)
    print(split, "verified", sum(t["calls"] for t in output))


if __name__ == "__main__":
    main(sys.argv[1])
