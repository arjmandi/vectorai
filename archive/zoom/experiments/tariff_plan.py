"""Seal the complete price-dependent dialogue before accessing actual review answers."""

import time

import numpy as np

from src.data import CACHE
from src.edge_data import digest
from src.native import extension
from src.tariff import Q, audit, integer, plan
from src.vertex_study import verify

from .carry_plan import source
from .common import write

HOME = CACHE / "tariff"


def seals():
    for item in (
        "TARIFF-PLAN",
        "TARIFF-LAW",
        "TARIFF-CODE",
        "CARRY-PLAN",
        "CARRY-SOLVER",
        "CARRY-GRADE",
        "CARRY-THRESHOLD",
        "CARRY-ROUTES",
        "CARRY-RESULTS",
    ):
        verify(item + ".sha256")


def file(b):
    return HOME / f"book-{b}.npz"


def main():
    seals()
    HOME.mkdir(exist_ok=True)
    extension("tariff")
    records = []
    for x, orders, cost, fn in source("test"):
        given = orders["given"]
        mass = orders["mass"]
        p = integer(mass)
        before = time.perf_counter()
        trace, line, tape = plan(given, p, cost, x.cost)
        elapsed = time.perf_counter() - before
        before = time.perf_counter()
        audit(given, p, cost, x.cost, trace, line, tape)
        checked = time.perf_counter() - before
        path = file(x.book)
        other = path.with_suffix(".stage.npz")
        np.savez(other, trace=trace, line=line, tape=tape)
        other.replace(path)
        v = np.abs(p / Q - mass).sum(1) / 2
        records.append(
            dict(
                book=x.book,
                n=len(p),
                seconds=elapsed,
                verify=checked,
                adaptive=trace[:, 0].sum(),
                fixed=trace[:, 1].sum(),
                largest=trace[:, 0].max(),
                states=trace[:, 2].sum(),
                peak=trace[:, 3].max(),
                segments=trace[:, 4].sum(),
                tv=v.mean(),
                worst=v.max(),
                branches=len(line) * 8,
                bytes=path.stat().st_size,
                review=digest(fn),
                sha256=digest(path),
            )
        )
        print("prices", x.book, len(p), len(line), round(elapsed, 4), flush=True)
    write("tariff_routes", records)


if __name__ == "__main__":
    main()
