"""Record test inputs without opening any more marks. A causal replay has fewer inputs."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS
from src.guten import Shelf, check
from src.guten_bank import capture, detail, restrict, root, validate
from src.guten_clauses import inputs as geometry
from src.guten_estimate import Models
from src.guten_features import PREFIXES, prep
from src.guten_profiles import profile
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_capture import load as bank
from .guten_data import ROOT, catalog, inputs
from .guten_fit import FILE, PROFILE
from .reader_replay import records


def verify():
    check_seals(
        "GUTEN-FIT",
        "GUTEN-FORECAST",
        "GUTEN-OBSERVATIONS",
        "GUTEN-PROFILES",
        "GUTEN-CLAUSES",
        "GUTEN-FIT-CODE",
    )
    for p, r in zip((FILE, PROFILE), records("guten_weights"), strict=True):
        check(p.name == r["name"] and digest(p) == r["sha"] and p.stat().st_size == int(r["bytes"]))


def profiles():
    check_seals("GUTEN-FIT", "GUTEN-PROFILES")
    check(digest(PROFILE) == records("guten_weights")[1]["sha"])
    with np.load(PROFILE) as h:
        raw = dict(h)
    check(set(raw) == {"initial", "all"})
    return {
        k: {0: profile(v), **{t: profile(v, k=t, method="compact") for t in (4, 16, 64, 256)}}
        for k, v in raw.items()
    }


def file(meta):
    f = ROOT / (meta["book"] + "-analysis")
    return f.with_suffix(".npz"), f.with_suffix(".json")


def load(meta):
    f, path = file(meta)
    info = json.loads(path.read_bytes())
    rec = info["book"]
    check(
        rec["input"] == meta["input"]
        and rec["book"] == meta["book"]
        and rec["split"] == meta["split"]
    )
    check(rec["sha"] == digest(f) and rec["bytes"] == f.stat().st_size)
    with np.load(f) as inp:
        x = dict(inp)
    validate(x, int(meta["questions"]))
    return x, info


def record(meta, models, pilot=False):
    f, path = file(meta)
    if path.exists() and not pilot:
        return load(meta)[1]
    t0 = clock()
    book = inputs(meta)
    stamp, data = bank(meta)
    t1 = clock()
    shelf = Shelf.build(book.chunks)
    index = geometry(shelf)
    t2 = clock()
    z, cost = capture(models, index, book.questions, data)
    t3 = clock()
    record = dict(
        book=meta["book"],
        split=meta["split"],
        input=meta["input"],
        observed=stamp["book"]["sha"],
        source=t1 - t0,
        index=t2 - t1,
        predict=t3 - t2,
        bytes_index=index[0].bytes,
        bytes_terms=index[1].bytes,
        bytes_forecast=sum(r.nbytes for r in z.values()),
    )
    if pilot:
        check(meta["split"] == "train")
        for count in PREFIXES:
            # Discard observations after the paid prefix and recompute rather than masking a score.
            partial = prep(data, "read", count)
            sub, _ = detail(models, index, book.questions, partial, "reply", count)
            scores = root(models, partial, "read", count)
            small = restrict(z, "read", count)
            for key, arr in (sub | scores).items():
                check(np.array_equal(arr, small[key]), "Unpaid inference used")
        print("causal", len(PREFIXES), len(book.questions), round(t3 - t2, 3))
        return z
    temp = f.with_suffix(".recording")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **z)
    temp.replace(f)
    record.update(sha=digest(f), bytes=f.stat().st_size)
    path.write_text(json.dumps(dict(book=record, cost=cost)) + "\n")
    checked, info = load(meta)
    check(all(np.array_equal(v, checked[k]) for k, v in z.items()))
    return info


def capture_set(split):
    check(split in ("pilot", "val", "test"))
    verify()
    check_seals("GUTEN-BANK")
    models = Models(FILE)
    if split == "pilot":
        record(catalog("train")[0], models, True)
        return
    check_seals("GUTEN-DISPLAY-PLAN")
    if split == "test":
        check_seals("GUTEN-SELECTION")
    path = "guten_" + split + "_"
    check(not (RESULTS / (path + "forecasts.csv")).exists())
    costs = []
    out = []
    t = clock()
    for m in catalog(split):
        info = record(m, models)
        r = info["book"]
        out.append(r)
        costs.extend(dict(book=m["book"], **a) for a in info["cost"])
        print(
            split,
            m["book"],
            len(out),
            round(r["predict"], 3),
            r["bytes"],
            round(clock() - t, 2),
            flush=True,
        )
    write(path + "forecasts", out)
    write(path + "effort", costs)


if __name__ == "__main__":
    check(len(sys.argv) == 2)
    capture_set(sys.argv[1])
