"""An answer-key comparison on existing menus. Exports only aggregate counts."""

import sys

from src import lychee, mango, papaya_order, quince
from src.fig import Record
from src.guten import check
from src.lychee_grade import selection
from src.mango_replay import REFERENCE, paid
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write
from .lychee_grade import reopen
from .quince_fixed import outcomes, prior


def extract(stage):
    tag = stage.upper()
    check_seals(
        "LYCHEE-PLAN",
        "LYCHEE-CORE",
        "LYCHEE-GRADE-CODE",
        "LYCHEE-" + tag + "-GRADED",
        "PAPAYA-ORDER-CODE",
        "QUINCE-FIXED-CODE",
        "MANGO-GRADE-CODE",
    )
    d = mango.reopen(stage)
    raw, _ = paid(stage, d)
    f, group, cluster = outcomes(stage, d, quince.reopen(stage), raw)
    x = papaya_order.reopen(stage)
    orig = prior(stage)
    chosen = reopen(stage)
    bids = lychee.reopen(stage)
    choices = selection(chosen)
    for role in ("main_48", "overall_48"):
        i = list(choices).index(role)
        record = Record.make(
            *choices[role], chosen["values"][i, 0], bids, x, f, group, cluster, orig["limit"]
        )
        yield role, record, orig["values"][REFERENCE].sum(0)[:4]


def run(action):
    check(action in ("export", "verify"))
    check_seals("FIG-PLAN", "FIG-CORE", "FIG-CODE")
    if action == "verify":
        check_seals("FIG-REPORT")
    counts, paired, parts = [], [], []
    for stage in ("tune", "check"):
        for role, study, ref in extract(stage):
            a, b = study.evaluate(ref)
            for out, body in ((counts, a), (paired, b), (parts, study.parts())):
                out.extend(dict(stage=stage, role=role, **row) for row in body)
            print(stage, role, len(counts), len(paired), flush=True)
    for k, data in (("cost", counts), ("paired", paired), ("parts", parts)):
        key = "fig_" + k
        if action == "export":
            write(key, data)
        check(table(key) == [{k: str(v) for k, v in row.items()} for row in data])
        print(action, key, len(data), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
