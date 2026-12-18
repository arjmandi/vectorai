"""Verify old fixtures and then both complete repetitions independently of their clock."""

import sys

import numpy as np

from src.cashew import HOME, load
from src.data import CACHE, squad
from src.guten import check
from src.macadamia_audit import path
from src.macadamia_time import MAIN, PROGRAMS, close_receipt
from src.macadamia_time_audit import number, receipt, review
from src.sumac_data import table
from src.tulip import digest
from src.velocity_store import check_seals

from .common import tokens, write
from .recovery_panels import workload


def fixtures():
    check_seals("MACADAMIA-PILOT", "CASHEW-PILOT", "QUEUE-LIVE-PILOT")
    pilot = load("pilot")
    original = squad("check")
    queue = original.docs[:256], [original.queries[i] for i in workload(original)[:48]]
    rows = []
    for t in PROGRAMS:
        if t.family == "fixed":

            def selected(r, t=t):
                return (r["policy"], r["mode"]) == (t.name, t.mode)

            (ref,) = filter(selected, table("macadamia_pilot_checks"))
            (stats,) = filter(selected, table("macadamia_pilot_cost"))
            f = path("pilot", t.name, t.mode)
            data = pilot
        elif t.family == "legacy":
            (ref,) = [
                r
                for r in table("queue_timed_pilot_services")
                if r["rep"] == "1" and r["method"] == t.name
            ]
            f = CACHE / "queue_timed" / "pilot" / (t.name + "-1.npz")
            data = queue
            stats = ref
        elif t == MAIN:
            (ref,) = table("cashew_pilot_audit")
            (stats,) = table("cashew_pilot_clock")
            f = HOME / "pilot-run.npz"
            data = pilot
        else:
            continue
        check(digest(f) == ref["sha"])
        with np.load(f) as a:
            z = close_receipt(dict(a), t)
        m = {k: number(v) for k, v in stats.items()}
        info, w = receipt(z, t, *data, tokens, m)
        rows.append(dict(policy=t.key, sha=ref["sha"], characters=sum(map(len, w)), **info))
    check(len(rows) == 28)
    return rows


def run(stage, act):
    check(stage in ("fixtures", "pilot", "check") and act in ("export", "verify"))
    check_seals(
        "MACADAMIA-TIME-AUDIT-PLAN",
        "MACADAMIA-TIME-AUDIT-CORE",
        "MACADAMIA-TIME-AUDIT-CODE",
        "MACADAMIA-TIME-CORE",
        "MACADAMIA-TIME-CODE",
    )
    if act == "verify":
        check_seals("MACADAMIA-TIME-" + stage.upper() + "-AUDIT")
    if stage == "fixtures":
        outputs = dict(audit=fixtures())
    else:
        check_seals("MACADAMIA-TIME-FIXTURES-AUDIT")
        _, _, audit, drift = review(stage, load(stage), tokens, load("pilot"))
        outputs = dict(audit=audit, drift=drift)
    for k, data in outputs.items():
        name = f"macadamia_{stage}_time_{k}"
        if act == "export":
            write(name, data)
        check(table(name) == [{q: str(v) for q, v in r.items()} for r in data])
        print("checked", name, len(data), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
