"""Measure how much of a word-by-word change in relevance is visible at each zoom."""

import mlx.core as mx
import numpy as np

from experiments.tulip_pilot import device, read, write
from src.petal import check
from src.petal_compare import deviations, scan
from src.petal_device import prepare
from src.petal_gather import measure
from src.tulip import LABELS, path, save, source
from src.velocity_store import check_seals


def main():
    check_seals(
        "PETAL-CORE",
        "PETAL-CHECKS",
        "PETAL-LAYOUT-CODE",
        "TULIP-LAYOUT",
        "TULIP-INPUT-CODE",
        "TULIP-INPUTS-PILOT",
        "TULIP-INPUTS-TRAIN",
        "TULIP-PILOT-CODE",
        "TULIP-RESOLUTION-PLAN",
        "TULIP-RESOLUTION-CODE",
    )
    (r,) = read("inputs_pilot")
    record = read("inputs_train")[0]
    check(record["book"] == r["book"])
    d, rows = source(r["book"], r["sha"], "fine")
    data, prompts = source(r["book"], record["sha"])
    coarse = d["items"][:, 6] <= 2
    n = int(coarse.sum())
    check(np.array_equal(d["items"][coarse], data["items"][:n]))
    short = [v for i, v in enumerate(rows) if coarse[i]]
    check(short == prompts[:n] and n == 258 and len(rows) == 1628)
    net, log = device()
    labels = prepare(net, LABELS)
    print(log, flush=True)
    records = []
    for name, asks in (("fine", rows), ("step8", short)):
        mx.reset_peak_memory()
        y, stats = measure(net, asks, labels, 768, 1792)
        sha = save(path(r["book"], "pilot-" + name), dict(values=y))
        if name == "fine":
            fine = y
        item = dict(
            name=name,
            book=r["book"],
            **stats,
            peak_bytes=mx.get_peak_memory(),
            **deviations(fine[coarse], y[coarse] if name == "fine" else y),
            sha=sha,
        )
        print(item, flush=True)
        records.append(item)
    metrics = [v for h in range(4) for v in scan(d, fine, h)]
    check(len(metrics) == 64)
    write("resolution", metrics)
    write("agreement", records)
    print("verified", len(metrics), len(records), flush=True)


if __name__ == "__main__":
    main()
