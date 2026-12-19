"""Reprice original service clocks and grade the two distinct competitor sets."""

import csv
import io
import json
import sys

import numpy as np

from src.data import RESULTS, ROOT
from src.guten import check
from src.lineage import PANELS
from src.service_trace import audit, measurement
from src.velocity_store import check_seals


def rows(k):
    with (RESULTS / f"{k}.csv").open() as f:
        return list(csv.DictReader(f))


def output(name, values, act):
    check(values and all(list(r) == list(values[0]) for r in values))
    buf = io.StringIO(newline="")
    out = csv.DictWriter(buf, fieldnames=list(values[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(values)
    path = RESULTS / f"service_trace_{name}.csv"
    if act == "export" and not path.exists():
        with path.open("xb") as f:
            f.write(buf.getvalue().encode())
    if act != "replay":
        check(path.read_bytes() == buf.getvalue().encode(), name)
    else:
        for a, b in zip(
            rows("service_trace_" + name), csv.DictReader(io.StringIO(buf.getvalue())), strict=True
        ):
            check(list(a) == list(b))
            for k in a:
                if a[k] != b[k]:
                    check(not (a[k].lstrip("-").isdigit() and b[k].lstrip("-").isdigit()), k)
                    check(np.isclose(float(a[k]), float(b[k]), rtol=1.0e-10, atol=2.0e-8), k)


def previous(values):
    def key(r):
        return r["panel"], int(r["measures"]), float(r["tolerance"])

    ref = {key(r): r for r in rows("lineage_service")}
    checked = 0
    for new in values:
        if new["pool"] == "all":
            old = ref.pop(key(new))
            for k in old.keys() & new.keys():
                if str(new[k]) != old[k]:
                    check(
                        old[k] and new[k] != "" and abs(float(new[k]) - float(old[k])) < 1.0e-8, k
                    )
                checked += 1
    check(not ref)
    return checked


def run(act):
    check(act in ("export", "verify", "replay"))
    check_seals(
        "SERVICE-TRACE-PLAN",
        "SERVICE-TRACE-CODE",
        "SERVICE-TRACE-SOURCES",
        "QUEUE-LIVE-DELIVERIES",
        "QUEUE-LIVE-GRADES",
        "QUEUE-LIVE-REPORT",
        "QUEUE-LIVE-BUDGET",
        "QUEUE-LIVE-CODE",
        "LINEAGE-CORE",
        "LINEAGE-RESULTS",
    )
    if act != "export":
        check_seals("SERVICE-TRACE-RESULTS")
    model = json.loads((ROOT / "output" / "recovery-live.json").read_bytes())["methods"][
        "need_direct_protected"
    ]
    check(
        model["kind"] == "single"
        and model["recovery"]["solver"] == "direct"
        and model["op"]["cap"] == 320
    )
    pay = {
        p: measurement(rows(f"queue_timed_{p}_services"), rows(f"queue_timed_{p}_indices"))
        for p in PANELS
    }
    info = {(r["panel"], r["method"]): r for r in rows("queue_timed_summary")}
    result = audit(rows("queue_timed_articles"), pay, info)
    print(act, "equal fields", previous(result["menu"]))
    for label, lines in result.items():
        output(label, lines, act)
        print(act, label, len(lines))


if __name__ == "__main__":
    run(sys.argv[1])
