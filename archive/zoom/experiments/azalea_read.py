"""Reproduce the exact paid inputs, commit one numerical derivative array per book."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.azalea import STEPS, encode
from src.azalea_device import Reader
from src.data import CACHE
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .azalea_inputs import HOME, build, inventory, path, read
from .common import write


def capture(m, r, net):
    start = clock()
    f = path(m)
    if f.with_suffix(".json").exists():
        rec, _ = read(m)
        if rec["source"] != r["sha"] or rec["models"] != r["models"]:
            raise ValueError("Different capture")
        return rec
    meta, calls, owners = build(m, r)
    scores = np.full(len(meta["reference"]), -np.inf)
    code = np.full((meta["ptr"][-1], 424), np.nan, dtype="<f2")
    words = 0
    tokens = 0
    padded = 0
    forward = 0.0
    rounded = derivative = zero = worst = 0.0
    batches = 0
    order = np.argsort([c.length for c in calls], kind="stable")
    ready = clock()
    cursor = 0
    while cursor < len(calls):
        stop = min(cursor + 8, len(calls))
        while stop > cursor + 1 and calls[order[stop - 1]].length * (stop - cursor) > 1600:
            stop -= 1
        take = order[cursor:stop]
        batch = [calls[i] for i in take]
        args = encode(batch, net.pad)
        tokens += int(args[1].sum())
        padded += int(args[1].size)
        t0 = clock()
        s, a, h, row, hidden = net.run(*args)
        forward += clock() - t0
        batches += 1
        zero = max(zero, row)
        worst = max(worst, hidden)
        for i, k in enumerate(take):
            c, o = calls[k], owners[k]
            pos = meta["ptr"][c.at] + c.left - meta["lo"][c.at]
            unrounded = o.reduce(a[i], h[i], "d")
            words += len(unrounded)
            piece = code[pos : pos + len(unrounded)]
            if not np.isnan(piece).all():
                raise ArithmeticError("Duplicate word")
            piece[:] = unrounded
            error = np.abs(piece - unrounded)
            rounded = max(rounded, float(error.max()))
            derivative = max(derivative, float(error[:, 4:360:6].max()))
            scores[c.at] = max(s[i], scores[c.at])
        cursor = stop
    stop = clock()
    if (
        not np.isfinite(code).all()
        or not np.isfinite(scores).all()
        or len(code) != words
        or zero >= 0.0001
        or worst != 0
    ):
        raise ArithmeticError("Inconsistent field")
    fresh = scores.reshape(30, STEPS)
    prior = meta["reference"].reshape(30, STEPS)
    err = np.abs(fresh - prior)
    top = int((fresh.argmax(1) != prior.argmax(1)).sum())
    alt = f.with_suffix(".stage.npz")
    np.savez(alt, **meta, score=scores, values=code)
    alt.replace(f)
    row = dict(
        book=m["book"],
        split=m["split"],
        input=m["input"],
        source=r["sha"],
        models=r["models"],
        questions=30,
        regions=30 * STEPS,
        reads=len(calls),
        words=words,
        keys=sum(len(o.positions) for o in owners),
        space=sum(o.spaces for o in owners),
        shared=sum(o.shared for o in owners),
        tokens=tokens,
        padded=padded,
        batches=batches,
        prepare=ready - start,
        device=forward,
        elapsed=stop - start,
        top=top,
        error=err.max(),
        mae=err.mean(),
        rounded=rounded,
        slope=derivative,
        zero=zero,
        hidden=worst,
        sha=digest(f),
        bytes=f.stat().st_size,
    )
    rec = f.with_suffix(".json")
    tmp = rec.with_suffix(".stage.json")
    tmp.write_text(json.dumps(row, sort_keys=False))
    tmp.replace(rec)
    if read(m)[0] != row:
        raise ArithmeticError("Archive check failed")
    return row


def main(split):
    if split not in ("train", "val", "test"):
        raise ValueError(split)
    HOME.mkdir(exist_ok=True)
    check_seals(
        "AZALEA-PLAN",
        "AZALEA-CHECKS",
        "AZALEA-CORE",
        "AZALEA-PROBE-CODE",
        "AZALEA-PROBE",
        "AZALEA-READ-CODE",
    )
    ordered, receipts = inventory()
    net = Reader.open(CACHE / "ettin")
    rows = []
    for m in ordered:
        if m["split"] != split:
            continue
        row = capture(m, receipts[m["book"]], net)
        rows.append(row)
        print(
            split,
            len(rows),
            m["book"],
            row["words"],
            round(row["elapsed"], 2),
            row["top"],
            round(row["error"], 5),
            flush=True,
        )
    write("azalea_" + split + "_capture", rows)
    print(
        split, "verified", len(rows), sum(r["words"] for r in rows), sum(r["elapsed"] for r in rows)
    )


if __name__ == "__main__":
    main(sys.argv[1])
