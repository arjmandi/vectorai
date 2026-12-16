"""Choose a threshold on development, then freeze all routes without opening held-out replies."""

import sys
import time

import numpy as np

from src.carry import MARGIN, METHODS, build, verify
from src.data import CACHE
from src.edge_data import digest
from src.native import extension
from src.rooted_features import patterns
from src.rooted_score import annotations
from src.vertex_data import titles
from src.vertex_study import verify as sealed

from .common import write
from .rooted_data import checks, files, load, read, tab

HOME = CACHE / "carry"
EXAMS = ("machine", "ideal")
THRESHOLD = 7.8


def source(split):
    if split not in ("val", "test"):
        raise ValueError("Check population")
    checks(
        "PLAN",
        "TRAIN",
        "EXAMPLES",
        "FITS",
        "READER",
        "SELECT",
        "SELECTION",
        "POLICY",
        split.upper(),
        split.upper() + "-LISTS",
    )
    sealed("INFLUENCE-" + split.upper() + ".sha256", ("results/influence_" + split + "_read.csv",))
    roles = files(split)
    books = tab(f"rooted_{split}_lists")
    logs = tab(f"influence_{split}_read")
    if len(roles) != len(books) or len(roles) != len(logs):
        raise ValueError("Missing edition")
    for b, item, row in zip(titles(split), books, logs, strict=True):
        if b != int(item["book"]) or b != int(row["book"]):
            raise ValueError("Changed book order")
        fn = CACHE / "roles" / f"influence-{b}.npz"
        if digest(fn) != row["sha256"]:
            raise ValueError("Different response archive")
        x = load(b, roles[b])
        orders = read("list-" + item["book"], item["sha256"])
        with np.load(fn, allow_pickle=False) as t:
            ids = t["ids"][:, :3]
            price = t["price"][:, :3].copy()
        if (
            price.shape != (len(x.ids), 3)
            or np.any((price < 3) | (price > 384))
            or not np.array_equal(ids, x.ids[:, :3])
        ):
            raise ValueError("Different prices or positions")
        yield x, orders, price, fn


def outcomes(x, fn):
    from .volume_data import gold

    with np.load(fn, allow_pickle=False) as t:
        values = t["z"][:, :3].copy()
    if values.shape != (len(x.ids), 3) or not np.isfinite(values).all():
        raise ValueError("Invalid paid observations")
    meta = annotations(gold(x.book), x.ids, x.cost, x.book)
    return values, meta


def choose(z, y):
    if (
        z.shape != y.shape
        or y.dtype != bool
        or z.ndim != 2
        or z.shape[1] != 3
        or not np.isfinite(z).all()
    ):
        raise ValueError("Check scoring inputs")
    rows = []
    for tenth in range(-80, 81):
        # Compare float64 grid points even when the stored score is float32.
        condition = z.astype(float) >= tenth / 10
        rows.append(
            dict(
                threshold=tenth / 10,
                decisions=z.size,
                correct=(condition == y).sum(),
                positives=condition.sum(),
                truth=y.sum(),
                matched=(patterns(condition) == patterns(y)).sum(),
            )
        )
    return rows, min(rows, key=lambda a: (-a["correct"], a["threshold"]))


def threshold():
    sealed("CARRY-PLAN.sha256")
    sealed("CARRY-SOLVER.sha256")
    examples = []
    for x, _, _, fn in source("val"):
        z, meta = outcomes(x, fn)
        examples.append((z, meta.support[:, :3] > 0))
    z, y = [np.concatenate(v) for v in zip(*examples, strict=True)]
    sweep, pick = choose(z, y)
    if pick["threshold"] != THRESHOLD or len(z) != 749:
        raise ArithmeticError("Development rule changed")
    write("carry_thresholds", sweep)
    write("carry_threshold", [pick])
    print("development", len(z), pick, flush=True)


def policy_file(b):
    if b not in titles("test"):
        raise ValueError("Only evaluation editions have a policy file")
    return HOME / f"policy-{b}.npz"


def charge(exam, price):
    if exam not in EXAMS:
        raise ValueError("Check decision type")
    return price if exam == "machine" else np.ones_like(price)


def main():
    for k in ("PLAN", "SOLVER", "THRESHOLD", "GRADE"):
        sealed(f"CARRY-{k}.sha256")
    extension("carry")
    HOME.mkdir(exist_ok=True)
    records = []
    times = []
    for x, orders, price, fn in source("test"):
        mass = orders["mass"]
        given = orders["given"]
        arrays = {}
        for exam in EXAMS:
            cost = charge(exam, price)
            for name, slack in MARGIN.items():
                key = f"{exam}_{name}"
                begin = time.perf_counter()
                r, a = build(given, mass, cost, slack)
                work = time.perf_counter() - begin
                before = time.perf_counter()
                results = verify(given, mass, cost, slack, r, a)
                checks = time.perf_counter() - before
                arrays[key + "_r"] = r
                arrays[key + "_a"] = a
                times.append(
                    dict(
                        book=x.book,
                        kind=exam,
                        margin=name,
                        requests=len(mass),
                        branches=8 * len(mass) * len(METHODS),
                        nodes=a[:, 1].sum(),
                        peak=a[:, 1].max(),
                        planned=a[:, 0].sum(),
                        relaxed=a[:, 3].sum(),
                        fixed=results.forecast[:, 1].sum(),
                        seconds=work,
                        audit=checks,
                    )
                )
        dest = policy_file(x.book)
        stage = dest.with_suffix(".stage.npz")
        np.savez(stage, **arrays)
        stage.replace(dest)
        records.append(
            dict(
                book=x.book,
                n=len(mass),
                bytes=dest.stat().st_size,
                review=digest(fn),
                sha256=digest(dest),
            )
        )
        print(
            "frozen", x.book, len(mass), round(sum(v["seconds"] for v in times[-8:]), 4), flush=True
        )
    write("carry_compute", times)
    write("carry_policies", records)


if __name__ == "__main__":
    {"threshold": threshold, "test": main}[sys.argv[1]]()
