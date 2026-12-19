"""All-pair reading with a second, analytic reference including the one-ticket case."""

import sys

from src.beacon import require
from src.dice import kernels
from src.dice_scale import SEPARATIONS, SIZES, check_result, create, design
from src.dice_trial import full, measurement
from src.velocity_store import check_seals

from .common import write
from .reader_replay import records

KEYS = ("adi_3", "linear_3", "adi_6", "linear_6", "adi_12", "linear_12", "dense")


def run():
    table = []
    checks = []
    for n, k in SIZES:
        bank = kernels(k, (3, 6, 12))
        for case in SEPARATIONS:
            d = design(n, k, case)
            w, p = create(d)
            repeat = 3 if n * k < 3000000 else 1
            if k <= 30:
                ref, stats = full(w, p, repeat)
                require(
                    ref[0, 0] == d["second"]
                    and ref[0, 1] == d["second"] + d["length"]
                    and ref[0, 2] == 1,
                    "Different integer optimum",
                )
                checks.append(dict(**d, **stats))
            for key in KEYS:
                v, bill = measurement(bank[key], w, p, repeat)
                row = dict(**d, method=key, **check_result(d, v), **bill)
                table.append(row)
                print(n, k, case, key, round(row["seconds"], 4), row["certified"], flush=True)
            del w
    write("dice_scale", table)
    write("dice_integer", checks)


def replay():
    table = records("dice_scale")
    configs = [design(n, k, case) for n, k in SIZES for case in SEPARATIONS]
    for r, (d, method) in zip(table, ((d, m) for d in configs for m in KEYS), strict=True):
        require(
            r["method"] == method and all(str(v) == r[k] for k, v in d.items()),
            "Different instance",
        )
        u, x, v, y = (int(r[k]) for k in ("numerator", "upper", "rival", "lower"))
        valid = u * y > v * x
        correct = int(r["start"]) == d["second"] and int(r["end"]) == d["second"] + d["length"]
        require(
            int(r["certified"]) == valid
            and int(r["correct"]) == correct
            and (not valid or correct)
            and float(r["seconds"]) > 0
            and int(r["bytes"]) == 8 * (d["n"] + 1) * int(r["columns"]),
            "Wrong winner or bill",
        )
    for r, d in zip(records("dice_integer"), [d for d in configs if d["k"] <= 30], strict=True):
        require(
            all(str(v) == r[k] for k, v in d.items()) and float(r["seconds"]) > 0,
            "Different full check",
        )
    print("verified", len(table), "rows", len(configs), "synthetic cases")


if __name__ == "__main__":
    check_seals("DICE-PLAN", "DICE-NUMERIC", "DICE-TRIAL-CODE", "DICE-SCALE-CODE")
    if sys.argv[1:] == ["export"]:
        run()
    else:
        require(len(sys.argv) == 1, "Omit arguments or use export")
    replay()
