"""Choose a writer from the packed rate geometry. Do not read test questions or labels."""

import csv
import time

import numpy as np

from src.compass import BITS
from src.compass_study import FIT_N, probes
from src.data import CACHE, RESULTS
from src.edge_data import digest
from src.rays_data import VOLUMES as EARLIER
from src.shelves import Envelope
from src.tangent_data import BOOKS
from src.widths import MENU, Alternative, decide, wanted

from .carriers_fit import open_table
from .common import write
from .widths_fit import prepare

FOLDER = CACHE / "shelves"
SOURCE = CACHE / "hop" / "volumes"
TITLES = tuple(b for b in range(24, 44) if b not in EARLIER)
FIXED = {
    "learned": MENU["tilt-04-learned-1-1"],
    "unit": MENU["tilt-04-unit-1-1"],
    "weighted": MENU["tilt-04-weighted-flat-0"],
    "slope": MENU["tilt-04-unit-flat-0"],
    "raw_tilt": Alternative("tilt", 16, "raw", "flat", False),
    "raw_max": Alternative("max", 16, "raw", "flat", False),
}
OPTIONS = {**MENU, **{s.key: s for s in FIXED.values()}}


def read_csv(name):
    with (RESULTS / f"shelves_{name}.csv").open() as f:
        return list(csv.DictReader(f))


def codes(b):
    meta = next(r for r in read_csv("codes") if int(r["book"]) == b)
    path = FOLDER / f"codes-{b}.npz"
    if (
        b not in TITLES
        or digest(path) != meta["sha256"]
        or digest(SOURCE / f"source-{b}.json") != meta["data"]
    ):
        raise ValueError("Unexpected token layout")
    with np.load(path, allow_pickle=False) as f:
        return f["ids"], f["ptr"]


def geometry():
    with (RESULTS / "volume_inventory.csv").open() as f:
        published = {int(r["book"]): r for r in csv.DictReader(f) if r["split"] == "test"}
    if set(published) != set(TITLES + EARLIER):
        raise ValueError("Different source roster")
    if [
        sum(int(published[b][k]) for b in TITLES)
        for k in ("paragraphs", "words", "questions", "exact", "aligned")
    ] != [83314, 4289683, 1547, 1469, 1513]:
        raise ArithmeticError("Unexpected edition counts")
    shared = open_table("average")
    layouts = {}
    rows = []
    for b in TITLES:
        start = time.perf_counter()
        ids, ptr = codes(b)
        envelope = Envelope.make(shared, ids, ptr)
        widths = envelope.widths
        layouts[b] = widths
        if envelope.passages != int(published[b]["paragraphs"]):
            raise ValueError("Incorrect source ranges")
        rows.append(
            dict(
                book=b,
                positions=len(ids),
                passages=len(ptr) - 1,
                packets=len(envelope.segments),
                allowance=envelope.allowance,
                fixed=envelope.fixed,
                **{f"r{i}": k for i, k in widths.items()},
                seconds=time.perf_counter() - start,
            )
        )
        print(b, len(ids), envelope.fixed, widths, flush=True)
    write("shelves_geometry", rows)
    return layouts


def election(layouts, dev):
    rows = []
    for b, d in layouts.items():
        scores = [
            {name: dev[title][name, d[spec.bits]] for name, spec in MENU.items()} for title in BOOKS
        ]
        selected = decide(*scores)
        for tag in ("field", "maximum"):
            choice = selected[tag]
            a, c = (s[choice.key] for s in scores)
            rows.append(
                dict(
                    book=b,
                    reader=tag,
                    candidate=choice.key,
                    width=d[choice.bits],
                    alice=a,
                    oz=c,
                    mean=(a + c) * 0.5,
                )
            )
    return rows


def selection():
    layouts = {int(r["book"]): {i: int(r[f"r{i}"]) for i in BITS} for r in read_csv("geometry")}
    records = read_csv("dev")
    grades = {
        k: {
            (r["candidate"], int(r["width"])): float(r["utility"])
            for r in records
            if r["book"] == k
        }
        for k in BOOKS
    }
    expected = election(layouts, grades)
    chosen = read_csv("pick")
    if [{k: str(v) for k, v in row.items()} for row in expected] != chosen or set(layouts) != set(
        TITLES
    ):
        raise ArithmeticError("Changed development decision")
    result = {b: dict(FIXED) for b in TITLES}
    for r in chosen:
        result[int(r["book"])][r["reader"]] = MENU[r["candidate"]]
    return layouts, result


def main():
    shapes = geometry()
    menu = wanted(shapes.values())
    shared = open_table("average")
    probes_dev = probes()[:FIT_N]
    prior = {}
    with (RESULTS / "widths_dev.csv").open() as f:
        for r in csv.DictReader(f):
            prior[r["book"], r["candidate"], int(r["width"])] = float(r["utility"])
    dev, rows, times = {k: {} for k in BOOKS}, [], []
    for k in BOOKS:
        start = time.perf_counter()
        fit = prepare(shared, k, probes_dev)
        checked = 0
        for item, width, row, _ in fit.candidates(menu):
            value = row["utility"]
            if (k, item.key, width) in prior:
                if abs(value - prior[k, item.key, width]) > 1e-12:
                    raise ArithmeticError("Changed calibration result")
                checked += 1
            dev[k][item.key, width] = value
            rows.append(dict(book=k, **row))
        if len(dev[k]) != len(menu):
            raise ValueError("Incomplete menu")
        times.append(
            dict(book=k, settings=len(menu), verified=checked, seconds=time.perf_counter() - start)
        )
        print(times[-1], flush=True)
    chosen = election(shapes, dev)
    write("shelves_dev", rows)
    write("shelves_dev_time", times)
    write("shelves_pick", chosen)
    selection()
    print("ok", len(chosen), len(rows), flush=True)


if __name__ == "__main__":
    main()
