"""Read all physical views once per question. Fit nothing and expose no original annotations."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.bluebell_read import Pack, capture, verify
from src.data import CACHE, ROOT
from src.guten import check
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .bluebell_views import inspect
from .common import write
from .lilac_inputs import requests
from .magnolia_inputs import tokenizer
from .rooted_data import tab

HOME = CACHE / "bluebell"
STRIDE = 56
SEALS = (
    "BLUEBELL-PLAN",
    "BLUEBELL-DEVICE-PLAN",
    "BLUEBELL-DEVICE",
    "BLUEBELL-VIEWS",
    "BLUEBELL-VIEWS-CODE",
    "BLUEBELL-READ-CODE",
    "BLUEBELL-PILOT",
    "MAGNOLIA-DEVICE",
    "FREESIA-PROBE-CODE",
    "HYACINTH-CODE",
    "MAGNOLIA-INPUT-CODE",
)


def file(part, begin):
    return HOME / (part + "-" + str(begin) + ".npz")


def data(part, r):
    dest = file(part, int(r["start"]))
    check(r["sha"] == digest(dest) and r["part"] == part)
    with np.load(dest) as f:
        return {k: f[k] for k in f}


def visit(part, begin, net, t, rows, baseline, code):
    start = clock()
    pack = Pack.make(t, rows)
    ready = clock()
    outfile = file(part, begin)
    meta = outfile.with_suffix(".json")
    if meta.exists():
        r = json.loads(meta.read_text())
        check(
            r["code"] == code
            and r["start"] == begin
            and r["signature"] == pack.sha
            and r["part"] == part
        )
        verify(pack, data(part, r))
        return r
    d, v = capture(net, pack)
    finished = clock()
    test = d["logp"][d["lookup"][:, -1], 0]
    change = int((test.argmax(1) != baseline.argmax(1)).sum())
    difference = np.max(abs(test - baseline))
    draft = outfile.with_suffix(".stage.npz")
    np.savez(draft, **d)
    draft.replace(outfile)
    rec = dict(
        part=part,
        start=begin,
        **v,
        code=code,
        baseline_error=float(difference),
        baseline_flips=change,
        prep=ready - start,
        seconds=finished - ready,
        bytes=outfile.stat().st_size,
        sha=digest(outfile),
    )
    checked = data(part, rec)
    verify(pack, checked)
    check(all(np.array_equal(checked[k], v, equal_nan=True) for k, v in d.items()))
    rec["store"] = clock() - finished
    candidate = meta.with_suffix(".stage.json")
    candidate.write_text(json.dumps(rec))
    candidate.replace(meta)
    return rec


def main(part):
    from hashlib import sha256

    from .freesia_probe import load
    from .lilac_read import restore

    HOME.mkdir(exist_ok=True)
    check_seals(*SEALS)
    code = sha256(b"".join((ROOT / (k + ".sha256")).read_bytes() for k in SEALS)).hexdigest()
    rows = requests(part)
    old, baseline, _ = restore(part)
    check(old == rows)
    plan = inspect(part, rows)
    check(
        [r for r in tab("bluebell_views") if r["part"] == part]
        == [{k: str(v) for k, v in t.items()} for t in plan]
    )
    t = tokenizer()
    net = load()
    records = []
    start = clock()
    for b in range(0, len(rows), STRIDE):
        r = visit(part, b, net, t, rows[b : b + STRIDE], baseline[b : b + STRIDE], code)
        records.append(r)
        print(
            part,
            b,
            r["questions"],
            r["physical"],
            round(r["seconds"], 3),
            r["baseline_flips"],
            round(r["baseline_error"], 6),
            round(clock() - start, 2),
            flush=True,
        )
    check(sum(v["distinct"] for v in records) == plan[0]["distinct"])
    check(sum(v["questions"] for v in records) == len(rows))
    write("bluebell_" + part + "_read", records)
    print("verified", part, len(records), sum(v["physical"] for v in records))


if __name__ == "__main__":
    main(sys.argv[1])
