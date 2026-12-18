"""Train only on the approved fitting split. Retain every frozen ordinary and graph fit."""

import json
import sys
from dataclasses import asdict
from time import perf_counter as clock

import numpy as np

from src.clover import METHODS
from src.clover_features import designs
from src.clover_fit import Targets, fit
from src.clover_store import HOME, fitted, load, write
from src.guten import check
from src.petal_store import commit, signature
from src.tulip import digest, save

from .lilac_inputs import dataset


def run(method):
    check(method in METHODS)
    code = signature(
        [
            "CLOVER-PLAN",
            "CLOVER-CORE",
            "CLOVER-STORE",
            "CLOVER-FIT-CODE",
            "LILAC-INPUTS",
            "LILAC-INPUT-CODE",
            method.upper() + "-FIT-PLAN",
            method.upper() + "-TRAIN-READ",
        ]
    )
    start = clock()
    HOME.mkdir(exist_ok=True)
    data = load(method, "train")
    y = Targets.make(dataset("train"))
    print(
        "loaded",
        method,
        len(data.lookup),
        len(y.label),
        len(set(y.group)),
        round(clock() - start, 2),
        flush=True,
    )
    records = []
    for j, d in enumerate(designs(method)):
        mark = clock()
        file = fitted(method, j)
        receipt = file.with_suffix(".json")
        key = commit((code, asdict(d)))
        if receipt.exists():
            row = json.loads(receipt.read_bytes())
            check(row["context"] == key and row["sha"] == digest(file))
        else:
            model = fit(data, d, y)
            sha = save(file, model)
            if d.kind == "ridge":
                p = len(model["matrix"])
                derivative = float(np.max(model["residual"]))
            else:
                p = int(model["columns"])
                derivative = ""
            row = dict(
                index=j,
                **asdict(d),
                columns=p,
                policies=len(list(d.policies())),
                exposures=len(y.label),
                clusters=len(set(y.group)),
                residual=derivative,
                seconds=clock() - mark,
                bytes=file.stat().st_size,
                context=key,
                sha=sha,
            )
            pending = receipt.with_suffix(".partial")
            pending.write_text(json.dumps(row, allow_nan=False) + "\n")
            pending.replace(receipt)
        print(
            method,
            j,
            d.family,
            d.signal,
            d.prior,
            d.kind,
            row["columns"],
            round(row["seconds"], 2),
            round(clock() - start, 2),
            flush=True,
        )
        records.append(row)
    write(method + "_fit", records)
    print("verified", method, len(records), sum(r["policies"] for r in records), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
