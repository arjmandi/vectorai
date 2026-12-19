"""Training-only arithmetic checks before reading the other question panels."""

import csv

import mlx.core as mx
import numpy as np

from src.daisy import LABELS, rows, source
from src.folio_run import device
from src.petal import check
from src.petal_compare import deviations
from src.petal_device import prepare, run
from src.petal_gather import measure as full
from src.petal_owner_device import measure as reduced
from src.tulip import ROOT
from src.velocity_store import check_seals

from .tulip_layout import check_other


def read(name):
    with (ROOT / "results" / ("daisy_" + name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def write(name, items):
    with (ROOT / "results" / ("daisy_" + name + ".csv")).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=items[0])
        w.writeheader()
        w.writerows(items)


def pilot():
    data = source("train", read("inputs")[0])
    sizes = np.diff(data["ptr"])
    n = len(sizes)
    indexes = [0, n // 3, 2 * n // 3, min(n - 8, max(0, int(np.argmax(sizes)) - 4))]
    requests = [s for j in indexes for s in rows(data, j, j + 8)]
    check(len(requests) == 32 and max(map(len, requests)) == sizes.max())
    return requests


def main():
    check_seals(
        "PETAL-CORE",
        "PETAL-CHECKS",
        "PETAL-LAYOUT-CODE",
        "PETAL-OWNER-CODE",
        "DAISY-PLAN",
        "DAISY-PILOT-PLAN",
        "DAISY-INPUT-CODE",
        "DAISY-INPUTS",
        "DAISY-PILOT-CODE",
        "TULIP-LAYOUT-CODE",
        "TULIP-PILOT-CODE",
    )
    requests = pilot()
    net, t = device()
    mx.set_cache_limit(160 * 1024**2)
    print("loaded", t, mx.get_active_memory(), mx.__version__, flush=True)
    table = prepare(net, LABELS)
    run(net, requests[:2], table, 512, "pad")
    out = []
    for mode, cap in (
        ("separate", 1),
        ("pad", 1024),
        ("tree", 512),
        ("full", 512),
        ("full", 768),
        ("owner", 768),
        ("reverse", 768),
    ):
        mx.reset_peak_memory()
        v = requests[::-1] if mode == "reverse" else requests
        if mode in ("full", "reverse", "owner"):
            y, meta = (reduced if mode == "owner" else full)(net, v, table, cap, 2048)
        else:
            y, meta = run(net, v, table, cap, mode)
            meta.update(attention=meta["physical"], largest=meta["peak"])
        if mode == "separate":
            target = y
        if mode == "reverse":
            y = y[::-1]
        meta.setdefault("queries", meta["attention"])
        errors = deviations(target, y)
        row = dict(mode=mode, cap=cap, **meta, maximum=mx.get_peak_memory(), **errors)
        out.append(row)
        print(
            mode,
            cap,
            row["physical"],
            row["attention"],
            row["queries"],
            round(row["elapsed"], 2),
            row["maximum"],
            errors["max_all"],
            errors["max_margin"],
            errors["changed"],
            flush=True,
        )
    guard = check_other(net, requests, table)
    write("pilot", out)
    write("sibling", guard)
    print("verified", len(out), len(guard), flush=True)


if __name__ == "__main__":
    main()
