"""Conditional risk and decisions. Verification needs only anonymous article totals."""

import csv
import sys

import numpy as np

from src.beacon import require
from src.data import RESULTS
from src.margin_fit import Forecast
from src.margin_grade import grade, totals
from src.velocity_store import check_seals

from .common import write


def fetch(stem):
    with (RESULTS / f"margin_{stem}.csv").open() as f:
        return list(csv.DictReader(f))


def run(verify):
    check_seals("MARGIN-PLAN", "MARGIN-FIT-CODE", "MARGIN-FIT", "MARGIN-CHECK-CODE")
    if not verify:
        from .margin_fit import read

        d = read("check")
        m = Forecast()
        out = m.forecast(d.cuts, d.sites)
        e, b = totals(d.cuts, d.labels, out)
        write("margin_check", [d.audit])
        write("margin_errors", e)
        write("margin_articles", b)
        print(d.audit, flush=True)
    else:
        check_seals("MARGIN-CHECK")
    stats = grade(fetch("errors"), fetch("articles"))
    for stem, table in zip(("risks", "widths", "contrasts"), stats, strict=True):
        if not verify:
            write("margin_" + stem, table)
        else:
            for a, r in zip(fetch(stem), table, strict=True):
                require(
                    set(a) == set(r)
                    and all(
                        a[k] == v
                        if isinstance(v, str)
                        else np.isclose(float(a[k]), v, rtol=0, atol=2e-12)
                        for k, v in r.items()
                    ),
                    stem,
                )
        print(stem, len(table), flush=True)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["verify"]), "Usage: [verify]")
    run(bool(sys.argv[1:]))
