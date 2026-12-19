"""Build common training and selection features. No reference annotations are opened."""

import sys
import time

from src.guten import check
from src.kapok_inputs import load, measurements, path
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def run(part, act):
    check(part in ("fit", "val") and act in ("export", "verify", "check"))
    check_seals("KAPOK-INPUTS-CODE", "KAPOK-INPUTS", "KAPOK-INPUTS-PLAN")
    if act != "export":
        check_seals("KAPOK-" + part.upper() + "-FEATURES")
    name = f"kapok_{part}_features"
    if act == "check":
        batch = load(part)
        print(part, "joined", len(batch.ptr) - 1, batch.x.shape, batch.digest())
        return
    rows = []
    start = time.perf_counter()
    for j, (receipt, batch) in enumerate(measurements(part)):
        f = path(part, j)
        check(not f.exists() if act == "export" else f.exists())
        sha = save(f, batch.save_data())
        r = {k: receipt[k] for k in ("part", "block", "offset", "pages", "distinct", "inputs")}
        r.update(features=len(batch.names), arrays=batch.digest(), sha=sha, bytes=f.stat().st_size)
        rows.append(r)
        print(
            part,
            act,
            j,
            len(batch.x),
            len(batch.names),
            r["bytes"],
            round(time.perf_counter() - start, 2),
            flush=True,
        )
    if act == "export":
        write(name, rows)
    check(table(name) == [{k: str(v) for k, v in row.items()} for row in rows])
    print("verified", name, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
