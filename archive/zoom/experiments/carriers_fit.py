"""Select on two small titles, then write selected packages on four other volumes."""

import csv
import hashlib
import sys
import time

import numpy as np

from src.bearings_bank import Bank, read_doc, source_ptr
from src.carriers_fit import ALL, PANELS, TABLES, Writer, choose, dictionary
from src.compass import CAP, Packet, Shared, unit
from src.compass_study import FIT_N, TITLE, calibration, probes
from src.compass_study import FOLDER as PRIOR
from src.data import CACHE, RESULTS
from src.edge_data import digest
from src.rays_data import VOLUMES
from src.tangent_data import BOOKS

from .common import write

FOLDER = CACHE / "carriers"


def tables():
    old = Shared.load(PRIOR / "shared.npz")
    f = len(old.table)
    counts, sums = np.zeros(f, np.int64), np.zeros_like(old.table, dtype=float)
    for title in TITLE:
        ids, v = calibration(title)
        counts += np.bincount(ids, minlength=f)
        for k in range(0, len(v), 2048):
            np.add.at(sums, ids[k : k + 2048], unit(v[k : k + 2048]))
    if counts.sum() != 80859 or (counts > 0).sum() != 5942:
        raise ValueError("Check calibration sources")
    only = np.load(FOLDER / "isolated.npy", mmap_mode="r")
    carry = np.load(FOLDER / "carried.npy", mmap_mode="r")
    norm = np.linalg.norm(carry.astype(float), axis=1)
    if norm.max() > 1 + 1e-6 or norm.min() <= 0:
        raise ArithmeticError("Unexpected mean length")
    stats = []
    for name in TABLES:
        t = time.perf_counter()
        shared = dictionary(name, old, counts, sums, only, carry)
        p = FOLDER / f"{name}.npz"
        shared.save(p)
        if shared.digest() != Shared.load(p).digest():
            raise ValueError("Cannot deploy the dictionary")
        length = np.linalg.norm(shared.table.astype(float), axis=1)
        for k, keep in (("all", counts >= 0), ("known", counts > 0), ("missing", counts == 0)):
            stats.append(
                dict(
                    table=name,
                    group=k,
                    n=int(keep.sum()),
                    bytes=p.stat().st_size,
                    mean=float(length[keep].mean()),
                    low=float(length[keep].min()),
                    carried=float(norm[keep].mean()),
                    q05=float(np.quantile(norm[keep], 0.05)),
                    q95=float(np.quantile(norm[keep], 0.95)),
                    seconds=time.perf_counter() - t,
                    sha256=digest(p),
                    check=shared.digest().hex(),
                )
            )
    write("carriers_tables", stats)


def open_table(name):
    with (RESULTS / "carriers_tables.csv").open() as f:
        own = next(r for r in csv.DictReader(f) if r["table"] == name)
    path = FOLDER / f"{name}.npz"
    if digest(path) != own["sha256"]:
        raise ValueError("Shared digest mismatch")
    return Shared.load(path)


def volume(name, specs, dev=False):
    selected, records, times = {}, [], []
    t = time.perf_counter()
    orig = open_table("prior")
    q = Bank.load(name).ask if dev else None
    ordinary = probes()[:FIT_N]
    panels = tuple(p for p in PANELS if any(s.panel == p for s in specs))
    task = Writer(
        orig,
        read_doc(name, "v"),
        read_doc(name, "ids"),
        source_ptr(name),
        ordinary,
        q,
        panels=panels,
    )
    stamp = hashlib.sha256(task.sample.astype("<i8")).hexdigest()

    def mark(case, start, n):
        duration = time.perf_counter() - start
        times.append(
            dict(
                book=name,
                stage=case,
                positions=len(task.ids),
                passages=len(task.ptr) - 1,
                distinct=task.count,
                dev=int(len(task.u) - task.count),
                writers=n,
                seconds=duration,
                sample=stamp,
            )
        )
        print(name, case, n, round(duration, 3), flush=True)

    mark("source", t, 0)
    for k in TABLES:
        wanted = [s for s in specs if s.table == k]
        if not wanted:
            continue
        t = time.perf_counter()
        shared = orig if k == "prior" else open_table(k)
        for spec, row, blob in task.candidates(shared, wanted):
            if spec.name in selected:
                raise ValueError("Repeated writer")
            if dev:
                key = hashlib.sha256(blob).hexdigest()
                selected[spec.name] = row["utility"]
            else:
                p = FOLDER / f"{name}-{spec.name}.vzc"
                p.write_bytes(blob)
                packet = Packet.read(p.read_bytes(), shared)
                if p.stat().st_size > CAP or packet.coef.shape != (len(task.ptr) - 1, row["width"]):
                    raise ValueError("Invalid deployment")
                key = digest(p)
                selected[spec.name] = key
            records.append(dict(book=name, **row, sha256=key))
        mark(k, t, len(wanted))
    if len(selected) != len(specs):
        raise ValueError("Lost a configuration")
    return selected, records, times


def develop():
    tables()
    scores, rec, timing = [], [], []
    for name in BOOKS:
        sel, rows, stages = volume(name, list(ALL.values()), True)
        scores.append(sel)
        rec.extend(rows)
        timing.extend(stages)
    decision = choose(scores)
    picks = []
    for k, spec in sorted(decision.items()):
        score = [s[spec.name] for s in scores]
        picks.append(
            dict(reader=k, candidate=spec.name, alice=score[0], oz=score[1], mean=np.mean(score))
        )
        print(k, spec.name, round(np.mean(score), 5), flush=True)
    write("carriers_dev", rec)
    write("carriers_dev_time", timing)
    write("carriers_pick", picks)


def choices():
    with (RESULTS / "carriers_pick.csv").open() as f:
        known = {row["reader"]: ALL[row["candidate"]] for row in csv.DictReader(f)}
    with (RESULTS / "carriers_dev.csv").open() as f:
        dev = list(csv.DictReader(f))
    prior = choose(
        [{r["candidate"]: float(r["utility"]) for r in dev if r["book"] == b} for b in BOOKS]
    )
    if known != prior:
        raise ArithmeticError("Irreproducible selection")
    return known


def build():
    recipes = sorted(set(choices().values()))
    rec, timing = [], []
    for b in VOLUMES:
        _, rows, stages = volume(b, recipes)
        rec.extend(rows)
        timing.extend(stages)
    write("carriers_ready", rec)
    write("carriers_write", timing)


if __name__ == "__main__":
    {"dev": develop, "test": build}[sys.argv[1]]()
