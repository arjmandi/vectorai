"""Choose compute-only settings on one held-aside engineering probe. No addresses as labels."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.data import OUT
from src.spectral_path import Family

from .clock_data import read
from .common import write

PLAN = OUT / "clock.json"
WIDTH = 32
NAMES = ("full", "projected", "line", "cubic")


def configs(key):
    blocks = [8, 24, 64] if key == "large" else [16, 64, 192]
    for b in blocks:
        yield dict(kind="full", block=b)
        for t in (1e-5, 1e-9):
            yield dict(kind="projected", block=b, tolerance=t)
    for k in ("line", "cubic"):
        for scale in (0, 1, 2, 4):
            yield dict(kind=k, scale=scale)


def setup(key):
    start = time.perf_counter()
    z, r, q, parts = read(key)
    table = Family(z, r)
    size = table.duplicates.nbytes + table.r.nbytes + z.nbytes
    return (
        table,
        q,
        parts,
        dict(
            dataset=key,
            rows=table.n,
            dimension=table.d,
            copy_rows=len(table.duplicates),
            bytes=size,
            seconds=time.perf_counter() - start,
        ),
    )


def execute(f, q, n, c):
    op = c["kind"]
    details = {}
    start = time.perf_counter()
    if op == "full":
        runs = f.full(q, WIDTH, n, c["block"])
    elif op == "projected":
        runs, details = f.projected(q, WIDTH, n, c["block"], tolerance=c["tolerance"])
    else:
        runs, details = f.path(q, WIDTH, n, op, c["scale"])
    elapsed = time.perf_counter() - start
    return runs, dict(
        seconds=elapsed,
        runs=len(runs.start),
        bytes=runs.size,
        kind=op,
        config=json.dumps(c, sort_keys=True),
        intervals_n=n,
        candidates=f.n,
        **details,
    )


def match(u, v):
    if u.count != v.count:
        raise ValueError("Check grids")
    if np.array_equal(u.start, v.start) and np.array_equal(u.sets, v.sets):
        return 0
    check = np.union1d(u.start, v.start)
    lengths = np.diff(np.r_[check, u.count])
    return int(lengths[np.any(u.get(check) != v.get(check), axis=1)].sum())


def tune(keys):
    rng = np.random.default_rng(34941)
    chosen = {}
    prices = []
    for key in keys:
        f, qs, parts, info = setup(key)
        prices.append(info)
        rows = []
        q = qs[0]
        grid = 256
        ref = f.full(q, WIDTH, grid, 32)
        fine = f.path(q, WIDTH, 2**20, "cubic", 1)[0]
        if match(ref, fine.subset(2**12)):
            raise ArithmeticError("Mismatch on warm data")
        for c in rng.permutation(list(configs(key))):
            slow = c["kind"] in ("full", "projected")
            n = grid if slow else 2**20
            winner, item = execute(f, q, n, c)
            nerr = match(ref if slow else fine, winner)
            rows.append(dict(dataset=key, miss=nerr, **item))
            print(key, c, nerr, round(item["seconds"], 5), flush=True)
            if nerr:
                raise ArithmeticError("Inconsistent rankings")
        a = pd.DataFrame(rows)
        write(f"clock_tune_{key}", a.to_dict("records"))
        winners = a.sort_values(["seconds", "config"]).drop_duplicates("kind")
        chosen[key] = {r.kind: json.loads(r.config) for r in winners.itertuples()}
        assert len(chosen[key]) == 4
        print(key, chosen[key], flush=True)
        del f
    write("clock_preparation", prices)
    PLAN.write_text(json.dumps(chosen, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    tune(sys.argv[1:] or ["smoke", "library", "large"])
