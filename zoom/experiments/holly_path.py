"""Check all small integer laws against every nested alternative."""

import sys

from src.guten import check
from src.holly_path import example
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write


def run(act):
    check(act in ("export", "verify"))
    check_seals(
        "HOLLY-CORE",
        "HOLLY-UPPER-CORE",
        "HOLLY-UPPER-EXHAUSTIVE",
        "HOLLY-PATH-PLAN",
        "HOLLY-PATH-CORE",
        "HOLLY-PATH-CODE",
    )
    if act == "verify":
        check_seals("HOLLY-PATH-CHECK")
    ref = {(int(t["words"]), int(t["width"])): int(t["laws"]) for t in table("holly_upper")}
    rows = []
    for n in range(1, 6):
        for w in range(1, n + 1):
            t = example(n, w)
            check(len(t) == 13 and all(q["wrong"] == 0 and q["laws"] == ref[n, w] for q in t))
            rows.extend(t)
            print(
                n,
                w,
                t[0]["laws"],
                t[0]["triples"],
                t[0]["maximum"],
                sum(r["saved"] for r in t),
                flush=True,
            )
    name = "holly_path"
    if act == "export":
        write(name, rows)
    check(table(name) == [{k: str(v) for k, v in x.items()} for x in rows])


if __name__ == "__main__":
    run(*sys.argv[1:])
