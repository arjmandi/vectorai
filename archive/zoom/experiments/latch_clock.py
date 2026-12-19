"""Fast quotations under common or independent, previously unknown prices."""

import csv
import gc
import hashlib
import sys
from statistics import median
from time import perf_counter_ns

import numpy as np

from src.data import RESULTS
from src.latch import FIELDS, MODES, RANGE, TURNS, Reader, available, schedule, schedule_check
from src.native import extension
from src.rates_clock import STEPS

from .common import write
from .rates_clock import digest
from .rates_input import records


def previous(part):
    archive = {}
    with (RESULTS / f"rates_{part}_checks.csv").open() as f:
        for record in csv.DictReader(f):
            fold = int(record["fold"])
            level = int(record["level"])
            key = fold, level
            item = float(record["price"]), record["digest"]
            if archive.setdefault(key, item) != item:
                raise ArithmeticError("Previous systems disagree")
    return archive


def targets(x, p, a, key, mode, old):
    if mode == "common":
        out = []
        for i, b in enumerate(a, 1):
            price, signature = old[key, i]
            if price != b[0]:
                raise ValueError("Fees changed")
            out.append(signature)
        return out
    t = extension("rates").field(x, p)[0]
    return [digest(*schedule_check(t, p, fees)) for fees in a]


def measure(mode, fold, run, rank, name, x, p, menu, reference):
    gc.collect()
    start = perf_counter_ns()
    reader = Reader(x, p, name)
    build = (perf_counter_ns() - start) * 1.0e-9
    reading = 0.0
    size = events = 0
    witness = hashlib.sha256()
    for i, a in enumerate(menu, 1):
        tick = perf_counter_ns()
        counts, result = reader.read(a)
        reading += (perf_counter_ns() - tick) * 1.0e-9
        if (
            counts.shape != p.shape
            or counts.dtype != np.int32
            or result.shape != (counts[-1],)
            or result.dtype != np.int32
            or len(result) % 2
        ):
            raise ArithmeticError("Invalid response shape")
        signature = digest(counts, result)
        if signature != reference[i - 1]:
            raise ArithmeticError(("Different response", mode, fold, run, name, i))
        witness.update(bytes.fromhex(signature))
        size += counts.nbytes + result.nbytes
        events += len(result)
        del counts, result
        if i in STEPS:
            yield dict(
                mode=mode,
                fold=fold,
                run=run,
                rank=rank,
                method=name,
                floor=int(name in RANGE),
                field=int(name in FIELDS),
                prices=i,
                queries=len(p) - 1,
                tokens=len(x),
                build_s=build,
                read_s=reading,
                elapsed=build + reading,
                kept=reader.space,
                allocated=reader.allocated,
                lookups=reader.rollup,
                events=events,
                bytes=size,
                digest=witness.hexdigest(),
            )


def summarize(rows, nfolds, turns):
    totals = []
    summary = []
    costs = (
        "queries",
        "tokens",
        "build_s",
        "read_s",
        "elapsed",
        "kept",
        "allocated",
        "lookups",
        "events",
        "bytes",
    )
    for mode in MODES:
        for level in sorted({v["prices"] for v in rows}):
            table = [r for r in rows if r["prices"] == level and r["mode"] == mode]
            for fold in range(nfolds):
                block = [r for r in table if r["fold"] == fold]
                if len({r["digest"] for r in block}) != 1:
                    raise ArithmeticError("Check time trial digests")
            values = {}
            for name in available(mode):
                cells = []
                for run in range(turns):
                    sub = [d for d in table if d["method"] == name and d["run"] == run]
                    if sorted(r["fold"] for r in sub) != list(range(nfolds)):
                        raise ValueError("Incomplete panel")
                    data = {k: sum(row[k] for row in sub) for k in costs}
                    cells.append(data)
                    totals.append(dict(mode=mode, prices=level, run=run, method=name, **data))
                values[name] = {k: median(s[k] for s in cells) for k in costs}
                values[name]["low"] = min(s["elapsed"] for s in cells)
                values[name]["high"] = max(s["elapsed"] for s in cells)
            for name, info in values.items():
                direct = [
                    k for k in values if k not in FIELDS and (k not in RANGE or name in RANGE)
                ]
                fastest = min(direct, key=lambda k: values[k]["elapsed"])
                relative = {"vs_online": values["online"]["elapsed"] / info["elapsed"]}
                if mode == "common":
                    relative["vs_old"] = values["second"]["elapsed"] / info["elapsed"]
                else:
                    relative["vs_old"] = ""
                summary.append(
                    dict(
                        mode=mode,
                        prices=level,
                        method=name,
                        floor=int(name in RANGE),
                        field=int(name in FIELDS),
                        baseline=fastest,
                        **info,
                        vs_direct=values[fastest]["elapsed"] / info["elapsed"],
                        **relative,
                    )
                )
    return totals, summary


def main(part):
    if part not in ("pilot", "test"):
        raise ValueError("Check trial name")
    nfolds, turns, limit = (1, 1, 9) if part == "pilot" else (10, TURNS, 257)
    for name in ("rates", "rates_gate", "latch"):
        extension(name)
    old = previous(part)
    rows = []
    for key in range(nfolds):
        data = records(key, "dev" if part == "pilot" else "test")
        x, p = data["values"], data["ptr"]
        for mode in MODES:
            menu = schedule(mode, key, len(p) - 1, limit)
            ref = targets(x, p, menu, key, mode, old)
            for run in range(turns):
                methods = list(available(mode))
                if (key + run) % 2:
                    methods.reverse()
                j = (key + 3 * run) % len(methods)
                for rank, name in enumerate(methods[j:] + methods[:j]):
                    rows.extend(measure(mode, key, run, rank, name, x, p, menu, ref))
            print(key, mode, len(rows), flush=True)
    totals, results = summarize(rows, nfolds, turns)
    key = f"latch_{part}_"
    write(key + "blocks", rows)
    write(key + "totals", totals)
    write(key + "results", results)
    for r in results:
        if r["prices"] == limit:
            print(r["mode"], r["method"], round(r["elapsed"], 5), round(r["vs_direct"], 3))


if __name__ == "__main__":
    main(sys.argv[1])
