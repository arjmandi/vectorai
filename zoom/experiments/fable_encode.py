"""Label-free score ledger. A completed book can be reopened after interruption."""

import hashlib
import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import CACHE, RESULTS
from src.fable_encoder import Engine, measure
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .fable_data import COUNTS, ROOT, catalog, check, inputs
from .reader_replay import records

ENGINES = {"bge": False, "msmarco": True}


def file(story, kind):
    check(kind in ENGINES)
    return ROOT / f"{int(story)}-{kind}.npz"


def reopen(meta, plan, model=None):
    f = file(meta["story"], plan["kind"])
    check(plan["input"] == meta["input"] and digest(f) == plan["sha"])
    check(model is None or model == plan["model"])
    shape = int(meta["questions"]), int(meta["sections"])
    with np.load(f) as z:
        want = 1 if ENGINES[plan["kind"]] else 14
        check(len(z.files) == want)
        vals = {k: z[k] for k in z.files}
    check(all(v.shape == shape and np.isfinite(v).all() for v in vals.values()))
    return vals


def load_scores(kind):
    pairs = records("fable_" + kind)
    return {r["story"]: r for r in pairs}


def run(kind, trial=False):
    check_seals("FABLE-PLAN", "FABLE-READ", "FABLE-DATA", "FABLE-ENCODER")
    start = clock()
    engine = Engine(CACHE / kind, ENGINES[kind])
    model = hashlib.sha256(json.dumps(engine.files, sort_keys=True).encode()).hexdigest()
    print(kind, model, round(clock() - start, 3), flush=True)
    name = "fable_" + kind
    check(trial or not (RESULTS / (name + ".csv")).exists())
    logs = []
    for sp in COUNTS:
        for meta in catalog(sp):
            f = file(meta["story"], kind)
            path = f.with_suffix(".json")
            if trial and (sp != "train" or int(meta["story"]) not in (0, 1)):
                continue
            if trial or not path.exists():
                book = inputs(meta)
                t0 = clock()
                vals, cost = measure(engine, book)
                seconds = clock() - t0
                row = dict(
                    split=sp,
                    story=meta["story"],
                    kind=kind,
                    input=meta["input"],
                    model=model,
                    reads=int(meta["reads"]),
                    **cost,
                    seconds=seconds,
                )
                if trial:
                    print(row, len(vals), flush=True)
                    continue
                temp = f.with_suffix(".part")
                with temp.open("wb") as s:
                    np.savez(s, **vals)
                temp.replace(f)
                row.update(sha=digest(f), bytes=f.stat().st_size)
                temp.write_text(json.dumps(row) + "\n")
                temp.replace(path)
            row = json.loads(path.read_bytes())
            check(row["split"] == sp and row["story"] == meta["story"] and row["kind"] == kind)
            reopen(meta, row, model)
            logs.append(row)
            print(
                sp,
                row["story"],
                len(logs),
                row["reads"],
                round(row["seconds"], 3),
                round(clock() - start, 2),
                flush=True,
            )
    if not trial:
        check(len(logs) == 278 and sum(x["reads"] for x in logs) == 194591)
        write(name, logs)


if __name__ == "__main__":
    check(len(sys.argv) in (2, 3) and (len(sys.argv) == 2 or sys.argv[2] == "pilot"))
    run(sys.argv[1], len(sys.argv) == 3)
