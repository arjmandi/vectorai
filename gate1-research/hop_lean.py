"""Paired development follow-up at the minimum full-rate layout used by every control."""

import gc
import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
from hop_packet import ARMS, SPEC, write
from hop_pilot import MODULES, measure
from hop_split import SPLIT, take
from modifier_wire import dictionary
from public_worker import worker
from relation_assets import shared
from surface_fit import CACHE, ROOT, checked
from surface_public import context, embeddings
from turn_write import sq

from common import digest, save_json, verify


def minimum(n):
    return 32 + (10 * n + 7) // 8


def prepared(info, raw):
    t0 = clock()
    assets = shared()
    m, tok, *_ = assets
    assets = (*assets, dictionary(tok))
    m.requires_grad_(False)
    t = clock()
    h = context(m, embeddings(m)[raw])
    dt = clock() - t
    cap = minimum(len(raw))
    out, trace = write(h, assets, cap)
    path = CACHE / "hop-lean"
    path.mkdir(exist_ok=True, parents=True)
    spec = {}
    for k, (w, stats) in out.items():
        dest = path / k
        dest.write_bytes(w)
        spec[k] = dict(sha256=digest(dest), **stats)
    note = dict(
        source=info,
        cap=cap,
        packets=spec,
        history=trace,
        target=hashlib.sha256(h.tobytes()).hexdigest(),
        energy=sq(h),
        center=sq(h - h.mean(0, dtype="f8")),
        encoder_s=dt,
        total_write_s=clock() - t0,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_json(ROOT / "hop-lean-write.json", note)
    return h, note, path


def main():
    start = clock()
    tok = checked()
    info, doc, raw = next(take(tok, json.loads(SPLIT.read_text()), "dev"))
    h, note, path = prepared(info, raw)
    saved = json.loads(SPEC.read_text())
    if note["target"] != saved["target"] or note["source"] != saved["source"]:
        raise ValueError("Mismatched paired experiment")
    print(note["cap"], "written", round(clock() - start, 1), flush=True)
    gc.collect()
    table = {}
    with worker(MODULES, "hop_reader") as c:
        for j, k in enumerate(ARMS, 1):
            t = note["packets"][k]
            buf = verify(path / k, t["sha256"]).read_bytes()
            if len(buf) != note["cap"]:
                raise ValueError("Budget changed")
            stats = measure(h, raw, doc, tok, buf, c)
            table[k] = stats
            print(
                j,
                len(ARMS),
                k,
                stats["correct"],
                stats["original"],
                stats["steps"],
                stats["supports"],
                round(100 * np.sqrt(stats["sse"] / note["center"]), 3),
                round(clock() - start, 1),
                flush=True,
            )
    save_json(
        ROOT / "hop-lean.json",
        dict(
            source=info,
            table=table,
            cap=note["cap"],
            elapsed_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
