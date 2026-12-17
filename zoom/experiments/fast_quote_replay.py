"""Verify the comparison and solver choice without the book data, device or private weights."""

import csv
import math
from collections import defaultdict
from statistics import median

import numpy as np

from src.velocity_store import ROOT, check_seals

STAT = ("arrays", "enumerate", "moving")
NETWORK = ("torch", "float_host", "float_metal", "half_host", "half_metal")
LENGTHS = (1, 2, 3, 7, 17, 31, 32, 33, 63, 64, 65, 123, 128, 255, 256, 257, 381, 384, 511, 512)


def check(valid):
    if not valid:
        raise ValueError("Inconsistent proposal comparison")


def read(key):
    with (ROOT / "results" / ("fast_quote_" + key + ".csv")).open(newline="") as src:
        return list(csv.DictReader(src))


def timing(mode, rows, impact, source):
    network = mode in ("cpu", "gpu")
    check(network or mode == "stats")
    order = NETWORK[:2] if mode == "cpu" else NETWORK if network else STAT
    n = 1 if mode == "cpu" else 3 if network else 5
    rng = np.random.default_rng(945201 if network else 81037)
    seq = [(r + 1, j, name) for r in range(n) for j, name in enumerate(rng.permutation(order), 1)]
    check(seq == [(int(r["rep"]), int(r["slot"]), r["method"]) for r in rows])
    check(tuple(r["method"] for r in impact) == order)
    seconds = defaultdict(list)
    for r in rows:
        t = float(r["total" if network else "seconds"])
        check(math.isfinite(t) and t > 0 and source["n"] == r["pairs" if network else "n"])
        if network:
            a, b = (float(r[k]) for k in ("forward", "decode"))
            check(min(a, b) > 0 and a + b <= t)
            check(all(source[k] == r[k] for k in ("tokens", "padded")))
        seconds[r["method"]].append(t)
    for r in impact:
        t = seconds[r["method"]]
        check(
            (min(t), median(t), max(t))
            == tuple(float(r[k]) for k in ("minimum", "median", "maximum"))
        )
        n = int(source["n"])
        check(int(r["n"]) == n)
        for k in ("intervals", "masks", "order", "codes", "prices", "both_stopped", "returns"):
            check(0 <= int(r[k]) <= n)
        check(int(r["returns"]) == int(r["codes"]) + int(r["different_span"]))
        check(0 <= int(r["different_span"]) <= min(int(r["intervals"]), int(r["both_stopped"])))
        check(0 <= int(r["changed_features"]) <= 24 * n)
        check((int(r["prices"]) == 0) == (float(r["price_error"]) == 0))
        if network:
            check(0 <= int(r["changed_logits"]) <= int(r["logits"]) == 3 * int(source["tokens"]))
            check(0 <= float(r["mean_error"]) <= float(r["max_error"]) < math.inf)
            check(
                0 <= int(r["returned_coordinates"]) <= int(r["coordinates"]) <= int(r["intervals"])
            )
            check(int(r["returned_coordinates"]) <= int(r["different_span"]))
        if r["method"] in ("arrays", "torch"):
            check(all(int(r[k]) == 0 for k in ("prices", "intervals", "order", "masks", "returns")))
    return {k: median(v) for k, v in seconds.items()}


def solver_audit(rows, gpu):
    modes = ("serial", "parallel", "metal") if gpu else ("serial", "parallel")
    check(
        [(int(r["length"]), r["method"]) for r in rows]
        == [(size, m) for size in LENGTHS for m in modes]
    )
    for r in rows:
        err, residual, constant = (float(r[k]) for k in ("error", "residual", "constant"))
        check(int(r["paths"]) == 192 and 0 <= err <= 5e-4 and err <= residual + 1e-10)
        check(0 <= constant <= err + 1e-10 and math.isfinite(residual))
    return max(float(r["error"]) for r in rows)


def replay():
    (raw,) = read("source")
    check([int(raw[k]) for k in ("n", "tokens", "padded")] == [3072, 476532, 487552])
    effects = read("statistics")
    t = timing("stats", read("time"), effects, raw)
    print("statistics", t["arrays"] / t["moving"], t["enumerate"] / t["moving"])
    for stage in ("cpu", "gpu"):
        modes = NETWORK if stage == "gpu" else NETWORK[:2]
        prefix = stage + "_"
        impact = read(prefix + "impact")
        setup = read(prefix + "setup")
        check(tuple(r["method"] for r in setup) == modes)
        for r in setup:
            check(r["sha"] == raw["model"] and r["n"] == raw["n"])
            check(all(0 <= float(r[k]) < math.inf for k in ("setup", "warm")))
        for k in effects[-1]:
            if k not in ("method", "median", "minimum", "maximum"):
                check(impact[0][k] == effects[-1][k])
        peak = solver_audit(read(prefix + "solves"), stage == "gpu")
        seconds = timing(stage, read(prefix + "times"), impact, raw)
        winner = min((v, k) for k, v in seconds.items() if k.startswith("float_"))[1]
        print(
            stage,
            winner,
            peak,
            "vs torch",
            seconds["torch"] / seconds[winner],
            "vs host path",
            seconds["float_host"] / seconds[winner],
        )
    return winner.split("_")[1]


if __name__ == "__main__":
    check_seals("FAST-QUOTE-PLAN", "FAST-QUOTE-STATS", "FAST-QUOTE-CPU", "FAST-QUOTE-GPU")
    print("verified solver", replay())
