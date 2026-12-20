"""Development diagnostic for joint sign prices. This does not transmit a packet."""

import json
from time import perf_counter as clock

import numpy as np
import torch
from angular_wire import read
from front_read import SHEET
from sign_law import FULL, logcost
from sign_price import CAP, strip
from sign_refresh import PROGRAMS, Filter
from sign_stream import SLOPE, route
from string_screen import small, source
from surface_fit import ROOT
from turn_planes import GRID
from turn_wire import values

from common import save_csv, save_json

BLOCK = 256


def evidence(angular, p, block=BLOCK):
    if block <= 0:
        raise ValueError("Block must be positive")
    full = read(angular, p)
    g = full["g"]
    q = values(p, g, full["level"], full["gain"])
    path = []
    used = np.zeros_like(full["signs"], bool)

    def visit(offset, i, a, c):
        if not np.array_equal(full["center"][i, a], c):
            raise ValueError("Unexpected measurement")
        sign = full["signs"][i, a]
        if (sign == 0).any() or used[i, a].any() or offset != len(path):
            raise ValueError("Reused or unobserved measurement")
        used[i, a] = True
        path.extend(zip(i, a, c, sign, strict=True))
        return (sign > 0).astype("u1")

    count = int(np.count_nonzero(full["signs"]))
    route(q, full["gain"], count, full["profile"], full["shift"], full["divisor"], visit)
    if len(path) != count:
        raise ValueError("Wrong number of signs")
    seq = []
    for j in range(0, count, block):
        i, a, c, s = np.asarray(path[j : j + block], int).T
        ll = np.zeros_like(q["valid"], dtype="f8")
        delta = q["expected"][i, :, a].astype("f8") - c[:, None] / GRID
        np.add.at(ll, i, -np.logaddexp(0.0, -SLOPE * delta * s[:, None]))
        seq.append(ll)
    return seq


def scan(model, parts, program):
    start = clock()
    loglike = np.zeros_like(parts[0])
    z = model.start
    before = model.count
    costs = []
    valid = model.model.valid[: model.model.n].numpy()
    for part in parts:
        z, q = model.forecast(program, z, loglike)
        costs.append(float(logcost(q, valid, part).sum()))
        loglike += part
    return dict(
        bits=sum(costs), stages=costs, calls=model.count - before, elapsed_s=clock() - start
    )


def main():
    start = clock()
    torch.set_num_threads(1)
    _, p, public, *_ = small()
    items = [x for x in json.loads(SHEET.read_text())["rows"] if x["cap"] == FULL]
    rows = []
    for j, x in enumerate(items, 1):
        orig = source(x)
        initial = strip(orig, -1)
        full = strip(orig, 0)
        parts = evidence(full, p)
        budget = 8 * (CAP - len(initial))
        with torch.inference_mode():
            model = Filter(read(initial, p), p, public)
            for program in PROGRAMS:
                rec = scan(model, parts, program)
                rows.append(
                    dict(i=x["i"], version=x["version"], method=program, available=budget, **rec)
                )
        if j == 1:
            save_json(ROOT / "sign-forecast-pilot.json", rows)
        print(j, len(items), round(clock() - start, 1), flush=True)
    save_json(ROOT / "sign-forecast.json", dict(block=BLOCK, rows=rows, elapsed_s=clock() - start))
    summary = []
    for name in PROGRAMS:
        r = [x for x in rows if x["method"] == name]
        summary.append(
            dict(
                method=name,
                records=len(r),
                fits=sum(x["bits"] <= x["available"] for x in r),
                bits=sum(x["bits"] for x in r),
                available=sum(x["available"] for x in r),
                calls=sum(x["calls"] for x in r),
                seconds=sum(x["elapsed_s"] for x in r),
            )
        )
    save_csv(ROOT / "sign-forecast.csv", summary)


if __name__ == "__main__":
    main()
