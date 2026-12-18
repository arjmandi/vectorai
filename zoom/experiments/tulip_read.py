"""Read all registered evidence prefixes independently of their annotations."""

import argparse
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.petal import check
from src.petal_compare import deviations
from src.petal_device import prepare, run
from src.petal_owner_device import measure
from src.petal_store import previous, record, signature
from src.tulip import COUNTS, LABELS, path, source
from src.tulip_read import CAP, EXPANSION, inventory, reopen, samples

from .tulip_pilot import device, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=COUNTS)
    part = parser.parse_args().split
    stamp = signature(
        [
            "PETAL-CORE",
            "PETAL-CHECKS",
            "PETAL-LAYOUT-CODE",
            "PETAL-OWNER-CODE",
            "PETAL-STORE",
            "TULIP-INPUT-CODE",
            "TULIP-PILOT-CODE",
            "TULIP-INPUTS-" + part.upper(),
            "TULIP-OWNER",
            "TULIP-RESOLUTION",
            "TULIP-DEVICE-PLAN",
            "TULIP-READ-CODE",
        ]
    )
    net, t = device()
    labels = prepare(net, LABELS)
    print("loaded", t, flush=True)
    records = []
    for i, r in enumerate(inventory(part)):
        start = clock()
        book = r["book"]
        f = path(book, "scores")
        evidence = dict(stamp=stamp, source=r["sha"], runtime=t["runtime"])
        shape = (int(r["prompts"]), 28, 2)
        row = previous(f, evidence, shape)
        if row is None:
            data, v = source(book, r["sha"])
            io = clock() - start
            mx.reset_peak_memory()
            z, stats = measure(net, v, labels, CAP, EXPANSION)
            peak = mx.get_peak_memory()
            check(z.shape == shape)
            loc = samples(np.diff(data["ptr"]))
            native, reference = run(net, [v[j] for j in loc], labels, 1, "separate")
            err = deviations(native, z[loc])
            meta = dict(
                split=part,
                book=book,
                input=r["sha"],
                runtime=t["runtime"],
                load=t["seconds"] if i == 0 else 0,
                model=t["model"],
                io=io,
                **stats,
                maximum=peak,
                checks=len(loc),
                extra=reference["logical"],
                verify=reference["elapsed"],
                **err,
            )
            row = record(f, evidence, meta, z)
        check(row["split"] == part and row["book"] == book)
        reopen(r, row)
        print(
            part,
            i + 1,
            book,
            row["prompts"],
            row["physical"],
            row["queries"],
            round(row["elapsed"], 2),
            round(clock() - start, 2),
            row["max_all"],
            row["changed"],
            flush=True,
        )
        check(
            row["changed"] == 0 and row["max_all"] == 0.0,
            "Investigate arithmetic deviation before continuing",
        )
        records.append(row)
    write("read_" + part, records)
    print("verified", part, len(records), sum(x["prompts"] for x in records), flush=True)


if __name__ == "__main__":
    main()
