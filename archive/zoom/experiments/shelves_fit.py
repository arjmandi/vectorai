"""Serialize and seal the search options for one book, before processing its questions."""

import hashlib
import json
import sys
import time

import numpy as np

from src.compass_study import FIT_N, probes
from src.edge_data import digest
from src.shelves import Envelope, read
from src.shelves_fit import compile_volume

from .carriers_fit import open_table
from .shelves_plan import FOLDER, codes, selection


def location(b, choice):
    return FOLDER / f"{b}-{choice.key}.vzs"


def store(path, value):
    stage = path.with_suffix(".stage")
    stage.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def load_projection(b):
    meta = json.loads((FOLDER / f"docs-{b}.json").read_bytes())
    p = FOLDER / f"v-{b}.npy"
    if int(meta["book"]) != b or digest(p) != meta["sha256"]:
        raise ValueError("Wrong deployment input")
    v = np.load(p, mmap_mode="r")
    if v.shape != (int(meta["positions"]), 384) or v.dtype != np.float16:
        raise ValueError("Wrong projection array")
    return v, meta


def main(b):
    start = time.perf_counter()
    times = {}

    def tick(k):
        seconds = time.perf_counter() - start
        times[k] = seconds
        print(b, k, round(seconds, 3), flush=True)

    shared = open_table("average")
    v, meta = load_projection(b)
    shapes, specs = selection()
    source = specs[b]
    ids, ptr = codes(b)
    plan = Envelope.make(shared, ids, ptr)
    if plan.widths != shapes[b] or meta["n"] != len(ptr) - 1:
        raise ValueError("Wrong shape")
    q = probes()[:FIT_N]
    tick("prepare")
    packed, positions = compile_volume(
        plan, sorted(set(source.values())), shared, q, v, ids, ptr, tick=tick
    )
    tick("compile")
    inventory = {}
    for spec, blob in packed.items():
        file = location(b, spec)
        file.write_bytes(blob)
        pack = read(file.read_bytes(), shared)
        np.testing.assert_array_equal(pack.ids, ids)
        np.testing.assert_array_equal(pack.ptr, ptr)
        inventory[spec] = dict(
            candidate=spec.key,
            mode=spec.mode,
            bits=spec.bits,
            width=pack.coef.shape[1],
            avg_lambda=float(pack.lam.mean()),
            bias=float(abs(pack.bias).mean()),
            count=plan.count,
            passages=plan.passages,
            fixed=plan.fixed,
            cap=plan.allowance,
            record=len(blob),
            sha256=digest(file),
        )
    tick("verified")
    report = dict(
        book=b,
        source=meta,
        profiles=times,
        shared=shared.digest().hex(),
        positions=hashlib.sha256(positions.astype("<i8")).hexdigest(),
        records=[dict(reader=k, **inventory[s]) for k, s in sorted(source.items())],
    )
    store(FOLDER / f"sealed-{b}.json", report)
    print("sealed", b, len(packed), len(report["records"]), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
