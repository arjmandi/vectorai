"""Freeze all shortlist decisions for four online streams before opening target files."""

import time

import numpy as np

from src.edge_data import digest
from src.reading_budget import log_wait
from src.role_features import HOME
from src.subjects_history import TEMPERATURE, address, book
from src.subjects_policy import ALL, BASES, DEPTH, SEEDS, Plan, fast, order
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write
from .influence_test import store
from .race_panel import display
from .subjects_fit import rows
from .subjects_read import TABLES, source


def chosen():
    verify("SUBJECTS-CHOICES.sha256", ("results/subjects_selected.csv",))
    options = [Plan.read(r) for r in rows("selected")]
    if [(p.depth, p.method) for p in options] != [(d, k) for d in DEPTH for k in ALL]:
        raise ArithmeticError("Incomplete freeze")
    return options


def path(b):
    if b not in titles("test"):
        raise ValueError("Check test books")
    return HOME / f"subjects-order-{b}.npz"


def freeze(b, observed, panel, plans):
    begin = time.perf_counter()
    fee = log_wait(observed, 1024)
    predicted = []
    selected = []
    details = []
    level = []
    n = len(fee)
    for seed in SEEDS:
        ix = order(seed, b, n)
        forecasts = {}
        for t in TEMPERATURE:
            subset, info = book(panel, t, ix)
            forecasts.update({(a, c, t): v for (a, c), v in subset.items()})
            details.append(dict(book=b, seed=seed, **info))
        increments = {}
        for table in TABLES:
            filtered = {p.signal: forecasts[p.signal] for p in plans if p.table == table}
            if filtered:
                delta = address(panel, filtered, table)
                increments.update({(table, k): v for k, v in delta.items()})
        single = []
        subject = []
        for p in plans:
            if p.method in BASES:
                delta = None
                top = np.full((n, 5), -1, dtype="i2")
            else:
                delta = increments[p.table, p.signal]
                top = np.argsort(-forecasts[p.signal], axis=1, kind="stable")[:, :5].astype("i2")
            priority = p.priority(panel["base" + str(p.depth)], fee, delta)
            shown = fast(priority, observed)
            if seed == 0:
                np.testing.assert_array_equal(shown, display(priority, observed, "single"))
                level.append(np.packbits(display(priority, observed, "nested"), axis=-1))
            single.append(np.packbits(shown[:, 0], axis=-1))
            subject.append(top)
        first = ix[0]
        for d in DEPTH:
            ref = next(i for i, p in enumerate(plans) if p.key == f"set_{d}")
            for j, p in enumerate(plans):
                if p.method in ("cold_match", "single", "broken") and p.depth == d:
                    np.testing.assert_array_equal(subject[j][first], subject[ref][first])
                    np.testing.assert_array_equal(single[j][first], single[ref][first])
        predicted.append(np.stack(subject))
        selected.append(np.stack(single))
    sel = np.stack(selected)
    where = np.stack(predicted)
    for j, p in enumerate(plans):
        if p.variant in (*BASES, "names", "shared", "cold"):
            for k in range(1, len(SEEDS)):
                np.testing.assert_array_equal(sel[k, j], sel[0, j])
                np.testing.assert_array_equal(where[k, j], where[0, j])
    duration = time.perf_counter() - begin
    dest = path(b)
    store(dest, dict(single=sel, nested=np.stack(level), top=where))
    log = dict(
        book=b,
        n=n,
        plans=len(plans),
        orders=len(SEEDS),
        seconds=duration,
        bytes=dest.stat().st_size,
        sha256=digest(dest),
    )
    return log, details


def main():
    for key in ("SUBJECTS-OBSERVE", "SUBJECTS-HISTORY", "SUBJECTS-SELECTION", "SUBJECTS-FINAL"):
        verify(key + ".sha256")
    plans = chosen()
    data, panel = source("test")
    output = []
    trace = []
    for b, a in panel.items():
        w = data["words"][data["title"] == b]
        row, pathinfo = freeze(b, w, a, plans)
        trace.extend(pathinfo)
        output.append(row)
        print(b, row["n"], round(row["seconds"], 3), flush=True)
    write("subjects_decisions", output)
    write("subjects_test_filter", trace)


if __name__ == "__main__":
    main()
