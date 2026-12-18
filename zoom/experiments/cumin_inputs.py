"""Check source identity and hold out all CARAWAY input questions, titles and copied passages."""

import sys

import numpy as np

from src.caraway_reader import WordReader
from src.cumin import FILES, HOME, TABLE, prepare
from src.data import RESULTS
from src.guten import check
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .fetch import download


def run(action):
    check(action in ("export", "verify"))
    check_seals("CUMIN-PLAN", "CUMIN-INPUT-CODE", "CARAWAY-SOURCES", "CARAWAY-READ-CODE")
    if action == "verify":
        check_seals("CUMIN-INPUTS")
    HOME.mkdir(exist_ok=True, parents=True)
    for f, (url, _size, _sha) in FILES.items():
        if not f.exists():
            download(url, f)
    data, counts, labels = prepare(WordReader())
    h = save(TABLE, data)
    result = []
    for k, name in enumerate(("train", "check")):
        mask = data["desc"][:, 5] == k
        result.append(
            dict(
                group=name,
                n=int(mask.sum()),
                titles=labels[k],
                pieces=int(np.diff(data["ptr"])[mask].sum()),
                cropped=int(data["desc"][mask, 3].sum()),
                limited=int(data["desc"][mask, 4].sum()),
                sha=h,
            )
        )
    for name, rows in [
        ("supply", [dict(raw=104071, **dict(sorted(counts.items())))]),
        ("inputs", result),
    ]:
        key = "cumin_" + name
        if action == "export":
            write(key, rows)
        else:
            import csv

            with (RESULTS / (key + ".csv")).open() as f:
                for a, b in zip(rows, csv.DictReader(f), strict=True):
                    check({k: str(v) for k, v in a.items()} == b)
    print("verified", action, counts, labels, len(data["ids"]), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
