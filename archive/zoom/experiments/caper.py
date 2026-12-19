"""Reselect time winners as a function of delivered quality, without changing prices."""

import sys

import numpy as np

from src.caper import compare
from src.data import RESULTS
from src.guten import check
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write


def run(act):
    check(act in ("export", "verify"))
    check_seals(
        "CAPER-PLAN",
        "CAPER-CORE",
        "CAPER-CODE",
        "MACADAMIA-TIME-GRADED",
        "CASHEW-GRADED",
        "MACADAMIA-TIME-GRADE-CORE",
        "MACADAMIA-TIME-AUDIT-CORE",
    )
    if act == "verify":
        check_seals("CAPER-RESULTS")
    with np.load(RESULTS / "macadamia_time_articles.npz", allow_pickle=False) as a:
        scores = dict(a)
    with np.load(RESULTS / "cashew_draws.npz", allow_pickle=False) as a:
        reference = {k: a[k] for k in ("reference", "valid", "count")}
    result = compare(scores, reference)
    prior = {
        (r["clock"], r["pool"], r["tolerance"]): r
        for r in table("macadamia_time_races")
        if r["trial"] == "mean" and r["reference"] == "both"
    }
    kept = 0
    for r in result["races"]:
        if r["measures"] == 4 and r["pool"] in ("all", "fixed"):
            t = prior[r["clock"], r["pool"], str(r["tolerance"])]
            check(t["winner"] == r["winner"] and t["speed"] == str(r["speed"]))
            check((r["qualified"], r["passes"]) == (int(t["eligible"]), int(t["passes"])))
            kept += 1
    check(kept == len(prior) == 8 and len(result["races"]) == 24)
    for k, data in result.items():
        name = "caper_" + k
        if act == "export":
            write(name, data)
        check(table(name) == [{q: str(v) for q, v in r.items()} for r in data])
        print("verified", name, len(data), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
