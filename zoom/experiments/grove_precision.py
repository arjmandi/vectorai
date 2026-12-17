"""Reproduce the measured numerical precision and certificate prices without a GPU."""

import sys

import numpy as np

from src.data import RESULTS
from src.grove import CELLS, DIM
from src.grove_code import BYTES, DEPTH
from src.grove_profile import PLANES, RAW, STORED
from src.guten import check
from src.guten_price import price_draws
from src.velocity_store import check_seals

from .common import write
from .defer_report import band
from .guten_data import catalog
from .reader_replay import records

SEED = 201240
REPS = 10000


def load():
    check_seals(
        "GROVE-CORE",
        "GROVE-CAPTURE",
        "GROVE-CAPTURE-CODE",
        "GROVE-PRECISION-CODE",
        "POOL-LISTS",
        "POOL-WRITE",
        "GROVE-PLAN",
    )
    data = records("grove_capture")
    o = {(r["book"], r["mode"]): r for r in records("grove_capture_methods")}
    p = {(r["book"], r["kind"], int(r["plane"])): r for r in records("grove_capture_proof")}
    index = {r["book"]: r for r in records("pool_lists")}
    check(len(data) == 100 and len(o) == 800 and len(p) == 700)
    for m, h in zip(catalog(), data, strict=True):
        k = m["book"]
        n = int(h["regions"])
        check(h["book"] == k and h["split"] == m["split"] and h["input"] == m["input"])
        check(index[k]["sha"] == h["lists"] and int(index[k]["cells"]) == 30 * n)
        check(int(h["base"]) == 2 * DIM * (n + int(m["passages"])))
        check(int(h["bounds"]) == n * CELLS * (DEPTH + 1) * 2)
        for t in STORED:
            r = o[k, t]
            check(int(r["resolution"]) == RAW.get(t, CELLS) and int(r["depth"]) == PLANES.get(t, 0))
            bytes_per_core = 2 * DIM * RAW[t] if t in RAW else BYTES * CELLS * PLANES[t]
            check(int(r["bytes"]) == n * bytes_per_core)
        for g, depth in (("relative", DEPTH), ("zero", 1)):
            alive = 30 * 32 * CELLS
            previous = np.inf
            for i in range(depth + 1):
                r = p[k, g, i]
                check(int(r["cores"]) == 30 * 32 and int(r["cells"]) == 30 * 32 * CELLS)
                check(int(r["bounds"]) == alive and int(r["read"]) == (alive if i else 0))
                check(0 <= int(r["alive"]) <= alive and 0 <= int(r["correct"]) <= 30 * 32)
                check(0 <= float(r["vector_squared"]) <= previous + 1e-8)
                previous = float(r["vector_squared"])
                alive = int(r["alive"])
                left = 30 * 32 - int(r["settled"])
                check(2 * left <= alive <= CELLS * left)
    return data, o, p


def evaluate():
    items, methods, proof = load()
    timing = []
    sizes = []
    deltas = []
    for group in ("test", "all"):
        rows = [r for r in items if group == "all" or r["split"] == group]
        keys = [r["book"] for r in rows]
        rng = price_draws(SEED, REPS, len(rows))
        n = sum(int(r["regions"]) for r in rows)
        base = sum(int(r["base"]) for r in rows)
        for t in STORED:
            a = [methods[k, t] for k in keys]
            sizes.append(
                dict(
                    group=group,
                    method=t,
                    regions=n,
                    base=base,
                    **{s: sum(int(r[s]) for r in a) for s in ("empty", "bytes")},
                    **{
                        s: sum(float(r[s]) for r in rows)
                        for s in ("seconds", "detail", "query_seconds")
                    },
                    **{s: sum(float(r[s]) for r in a) for s in ("prepare", "decode", "profile")},
                )
            )

        def array(kind, r, key, keys=keys):
            return np.array([float(proof[k, kind, r][key]) for k in keys])

        for kind, bits in (("relative", DEPTH), ("zero", 1)):

            def total(j, k, which=kind):
                return int(array(which, j, k).sum())

            cells = total(0, "cells")
            cores = total(0, "cores")
            price = 0
            reference = 2 * DIM * cells
            for j in range(bits + 1):
                # Stop at an intermediate precision and buy the original vectors of survivors.
                price += BYTES * total(j, "read") + 2 * total(j, "bounds")
                remains = total(j, "alive")
                final = price + 2 * DIM * remains
                same = total(j, "correct")
                timing.append(
                    dict(
                        group=group,
                        kind=kind,
                        plane=j,
                        cells=cells,
                        cores=cores,
                        vector=np.sqrt(array(kind, j, "vector_squared").sum() / cells),
                        scalar=np.sqrt(array(kind, j, "squared").sum() / cells),
                        mae=array(kind, j, "absolute").sum() / cells,
                        maximum=array(kind, j, "max_error").max(),
                        same=same,
                        agreement=same / cores,
                        complete=total(j, "settled"),
                        active=remains,
                        read=total(j, "read"),
                        plane_bytes=price,
                        whole=reference,
                        fallback=2 * DIM * remains,
                        total=final,
                        ratio=reference / final,
                        index=n * CELLS * (2 * DIM + (j + 1) * 2 + j * BYTES),
                    )
                )
        for a, b in [
            (("relative", i), ("relative", j)) for i in range(1, DEPTH + 1) for j in range(i)
        ] + [(("relative", 1), ("zero", 1))]:
            x, y = [
                np.sqrt((rng @ array(*v, "squared")) / (rng @ array(*v, "cells"))) for v in (a, b)
            ]
            gain = (rng @ (array(*a, "correct") - array(*b, "correct"))) / (
                rng @ array(*a, "cores")
            )
            deltas.append(
                dict(
                    group=group,
                    plane=a[1],
                    control=b[0],
                    depth=b[1],
                    **band("ratio", y / x),
                    **band("reduction", y - x),
                    **band("points", 100 * gain),
                )
            )
    return dict(precision=timing, space=sizes, accuracy=deltas)


def run(verify):
    if verify:
        check_seals("GROVE-PRECISION")
    for k, out in evaluate().items():
        name = "grove_" + k
        if not verify:
            check(not (RESULTS / (name + ".csv")).exists())
            write(name, out)
        for a, b in zip(records(name), out, strict=True):
            check(set(a) == set(b))
            for s, t in b.items():
                if isinstance(t, (np.floating, float)):
                    check(np.isclose(float(a[s]), t, atol=1e-10, rtol=1e-10))
                else:
                    check(a[s] == str(t))
        print("verified", name, len(out))


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    run(sys.argv[1] == "verify")
