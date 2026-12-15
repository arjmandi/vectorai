"""Freeze a rate decision per shape using only two development volumes."""

import csv
import hashlib
import sys
import time
from dataclasses import replace

from src.bearings_bank import Bank, read_doc, source_ptr
from src.compass import BITS, Plan
from src.compass_study import FIT_N, probes
from src.data import CACHE, RESULTS
from src.edge_data import digest
from src.rays_data import VOLUMES
from src.tangent_data import BOOKS
from src.widths import EARLIER, MENU, Fit, decide, shape, wanted

from .carriers_fit import open_table
from .common import write

FOLDER = CACHE / "widths"
PREVIOUS = "average-tilt-book-weighted-16"


def earlier(name):
    with (RESULTS / ("carriers_dev.csv" if name in BOOKS else "carriers_ready.csv")).open() as f:
        return next(
            r for r in csv.DictReader(f) if r["book"] == str(name) and r["candidate"] == PREVIOUS
        )


def geometry(table):
    data = {}
    for b in BOOKS + VOLUMES:
        ids = read_doc(b, "ids")
        ptr = source_ptr(b)
        plan = Plan.make(ids, ptr, len(table.table), table.digest(), table.width, True)
        data[b] = shape(plan)
    return data


def prepare(table, name, directions):
    return Fit(
        table,
        read_doc(name, "v"),
        read_doc(name, "ids"),
        source_ptr(name),
        directions,
        dev=Bank.load(name).ask if name in BOOKS else None,
    )


def selection(shapes, grades):
    keep = {}
    for b in (*VOLUMES, "original"):
        panel = []
        for k in BOOKS:
            budget = shapes[k if b == "original" else b]
            panel.append({name: grades[k][name, budget[spec.bits]] for name, spec in MENU.items()})
        elected = decide(*panel)
        for tag, spec in elected.items():
            a, c = (g[spec.key] for g in panel)
            keep[b, tag] = dict(candidate=spec.key, alice=a, oz=c, mean=(a + c) * 0.5)
    return keep


def develop():
    t = time.perf_counter()
    table = open_table("average")
    shapes = geometry(table)
    q = probes()[:FIT_N]
    details, grades, times = [], {}, []
    for b in BOOKS:
        start = time.perf_counter()
        task = prepare(table, b, q)
        search = wanted([shapes[b], *(shapes[k] for k in VOLUMES)])
        grades[b] = {}
        for spec, r, row, blob in task.candidates(search):
            key = hashlib.sha256(blob).hexdigest()
            if spec == EARLIER and r == shapes[b][16]:
                old = earlier(b)
                if old["sha256"] != key or abs(float(old["utility"]) - row["utility"]) > 1e-12:
                    raise ArithmeticError("Development replication failed")
            grades[b][spec.key, r] = row["utility"]
            details.append(dict(book=b, **row, sha256=key))
        if len(grades[b]) != len(search):
            raise ArithmeticError("Incomplete width search")
        elapsed = time.perf_counter() - start
        times.append(dict(book=b, rows=len(search), seconds=elapsed))
        print("dev", b, len(search), round(elapsed, 3), flush=True)
    elected = selection(shapes, grades)
    plan = [dict(book=b, **{f"r{i}": s[i] for i in BITS}) for b, s in shapes.items()]
    rows = [dict(book=b, reader=k, **fields) for (b, k), fields in elected.items()]
    write("widths_geometry", plan)
    write("widths_dev", details)
    write("widths_dev_time", times)
    write("widths_pick", rows)
    for row in rows:
        print(row["book"], row["reader"], row["candidate"], round(row["mean"], 5))
    print("seconds", time.perf_counter() - t)


def choices(table):
    with (RESULTS / "widths_dev.csv").open() as f:
        data = list(csv.DictReader(f))
    grades = {
        b: {(r["candidate"], int(r["width"])): float(r["utility"]) for r in data if r["book"] == b}
        for b in BOOKS
    }
    elected = selection(geometry(table), grades)
    with (RESULTS / "widths_pick.csv").open() as f:
        saved = {(r["book"], r["reader"]): r["candidate"] for r in csv.DictReader(f)}
    if {(str(b), k): r["candidate"] for (b, k), r in elected.items()} != saved:
        raise ValueError("Selection has changed")
    result = {}
    for b in VOLUMES:
        chosen = {k: MENU[r["candidate"]] for (obj, k), r in elected.items() if b == obj}
        chosen["unmatched"] = MENU[elected["original", "field"]["candidate"]]
        chosen["no_intercept"] = replace(chosen["field"], intercept=False)
        chosen["repeat"] = EARLIER
        result[b] = chosen
    return result


def build():
    table = open_table("average")
    elected = choices(table)
    q = probes()[:FIT_N]
    rec, times = [], []
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name in VOLUMES:
        start = time.perf_counter()
        task = prepare(table, name, q)
        elapsed = time.perf_counter() - start
        specs = elected[name]
        search = {(s, task.shape[s.bits]) for s in specs.values()}
        files = {}
        for spec, _r, row, blob in task.candidates(search):
            file = FOLDER / f"{name}-{spec.key}.vzc"
            file.write_bytes(blob)
            check = digest(file)
            if spec == EARLIER and check != earlier(name)["sha256"]:
                raise ArithmeticError("Mismatched replication")
            files[spec] = dict(**row, sha256=check)
        for k, s in sorted(specs.items()):
            rec.append(dict(book=name, reader=k, **files[s]))
        took = time.perf_counter() - start
        times.append(dict(book=name, source=elapsed, writers=len(files), seconds=took))
        print(name, len(files), round(took, 3), flush=True)
    write("widths_ready", rec)
    write("widths_write", times)


if __name__ == "__main__":
    {"dev": develop, "test": build}[sys.argv[1]]()
