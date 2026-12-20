"""Source-paired cost attribution on previously observed measurements."""

import json

import numpy as np
from front_read import SHEET
from prior_lag import PROBES, retention
from qa_report import gain
from sign_refresh_report import aggregate
from surface_fit import ROOT

from common import digest, save_csv

DIRECT = tuple(x for x in PROBES if x not in ("field", "force", "restart_field", "restart_force"))
TESTS = (
    ("field", DIRECT),
    ("force", DIRECT),
    ("restart_field", DIRECT),
    ("restart_force", DIRECT),
    ("restart_force", ("restart_single",)),
    ("restart_force", ("force",)),
    ("restart_single", ("single",)),
    ("restart_force", ("reset_force", "restart_phase_force")),
    ("field", ("single",)),
    ("force", ("single",)),
    ("matched", ("single",)),
    ("force", ("field",)),
    ("field", ("matched",)),
    ("matched", ("frozen",)),
    ("force", ("tied_force", "phase_force")),
    ("carry", ("zero",)),
    ("recomputing", ("zero",)),
    ("interaction", ("zero",)),
)
REGIONS = ("bits", "unique", "repeated", "first", "later")


def effects(cost):
    # Positive entries here are extra bits, before the gain function chooses its sign.
    a, b, c, d = (cost[x] for x in ("single", "matched", "force", "field"))
    carry = 0.5 * ((b - a) + (d - c))
    live = 0.5 * ((c - a) + (d - b))
    if not np.allclose(carry + live, d - a, rtol=0.0, atol=2.0e-10):
        raise ValueError("Non-additive partition")
    return dict(carry=carry, recomputing=live, interaction=d - b - c + a, zero=np.zeros_like(a))


def check(rows):
    if len(rows) != 20 * len(PROBES) or set(x["method"] for x in rows) != set(PROBES):
        raise ValueError("Incomplete matrix")
    for x in rows:
        if (
            abs(x["bits"] - x["repeated"] - x["unique"]) > 1.0e-9
            or abs(x["bits"] - sum(z["bits"] for z in x["stages"])) > 1.0e-9
            or x["first"] != x["stages"][0]["bits"]
        ):
            raise ValueError("Cost partition failed")
        x["later"] = x["bits"] - x["first"]
    aggregate(rows)


def report(rows):
    check(rows)
    summary = []
    for name in PROBES:
        r = [x for x in rows if x["method"] == name]
        summary.append(
            dict(
                method=name,
                versions=len(r),
                fits=sum(x["bits"] <= x["available"] for x in r),
                **{k: np.mean([x[k] for x in r]) for k in REGIONS},
                calls=sum(x["calls"] for x in r),
                seconds=sum(x["elapsed_s"] for x in r),
            )
        )
    paired = []
    for metric in REGIONS:
        _, cost, _ = aggregate([dict(x, bits=x[metric]) for x in rows])
        cost.update(effects(cost))
        for method, rivals in TESTS:
            out = gain(cost, method, list(rivals), -1, len(TESTS) * len(REGIONS))
            paired.append(
                dict(metric=metric, competition="all" if rivals == DIRECT else "named", **out)
            )
    return summary, paired


def main():
    data = json.loads((ROOT / "prior-lag.json").read_text())
    if (
        data["source"] != digest(SHEET)
        or data["reference"] != digest(ROOT / "sign-forecast.json")
        or data["carry"] != retention("field")
    ):
        raise ValueError("Reference changed")
    summary, paired = report(data["rows"])
    save_csv(ROOT / "prior-lag-summary.csv", summary)
    save_csv(ROOT / "prior-lag-comparisons.csv", paired)


if __name__ == "__main__":
    main()
