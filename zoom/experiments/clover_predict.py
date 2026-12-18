"""Compute decisions before scoring. No access to annotations or competing edits."""

import sys
from dataclasses import asdict
from time import perf_counter as clock

import numpy as np

from src.clover import METHODS, raw
from src.clover_features import designs
from src.clover_fit import predict
from src.clover_store import announce, fitted, load, records, reopen
from src.guten import check
from src.tulip import digest
from src.velocity_store import check_seals


def run(method, part):
    check(method in METHODS and part in ("dev", "test"))
    check_seals("CLOVER-PREDICT-CODE", "CLOVER-" + method.upper() + "-FIT", "CLOVER-FIT-CODE")
    if part == "test":
        check_seals("CLOVER-" + method.upper() + "-CHOICE")
    start = clock()
    data = load(method, part)
    decisions = list(raw(data))
    print("unfitted", method, part, len(decisions), round(clock() - start, 2), flush=True)
    rows = records(method + "_fit")
    for j, (d, r) in enumerate(zip(designs(method), rows, strict=True)):
        f = fitted(method, j)
        check(int(r["index"]) == j and all(r[k] == str(v) for k, v in asdict(d).items()))
        check(digest(f) == r["sha"])
        with np.load(f) as values:
            model = dict(values)
        items = list(predict(data, d, model))
        check(int(r["policies"]) == len(items))
        decisions.extend(items)
        if j % 10 == 0:
            print(
                "processed", method, part, j, len(decisions), round(clock() - start, 2), flush=True
            )
    methods, out = zip(*decisions, strict=True)
    y = np.stack(out, axis=-1)
    check(np.all(np.diff(y, axis=1)[np.diff(data.words, axis=1) == 0] == 0))
    announce(method, part, methods, y)
    policies, z = reopen(method, part)
    check(tuple(policies) == methods and np.array_equal(z, y))
    print("verified", method, part, y.shape, round(clock() - start, 2), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
