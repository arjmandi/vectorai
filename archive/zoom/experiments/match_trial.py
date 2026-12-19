"""Verify the integrated reader on a short case and run the fixed training-only pilot."""

import argparse

import numpy as np

from src.folio_data import ROOT, digest
from src.folio_handles import references
from src.folio_run import device, inventory, persist, table
from src.match_local import observe
from src.match_menu import chart, pilot
from src.match_run import drift, run

SHORT = "mixed_check"
PILOT = "mixed"
WARM_SEED = 532110
SEED = 532200


def verify_files(phase):
    names = [
        "MATCH-PLAN",
        "MATCH-TRIAL-PLAN",
        "MATCH-TRIAL-CODE",
        "MATCH-SERVICE-CODE",
        "MATCH-LOCAL-CODE",
        "MATCH-FIT-CODE",
        "MATCH-PACK-CODE",
        "MATCH-LAW",
        "SPINE-SERVICE-CODE",
        "SPINE-READ-CODE",
        "SPINE-STATE-CODE",
        "SPINE-LAW",
        "ORBIT-LAW",
        "ORBIT-FIT-CODE",
        "ORBIT-FIRST-CODE",
        "FOLIO-INPUTS",
        "FOLIO-SERVICE-CODE",
        "FOLIO-READ-CODE",
        "FOLIO-FIT-CODE",
        "FOLIO-INPUT-CODE",
    ]
    if phase == "pilot":
        names.append("MATCH-INTERFACE")
    for name in names:
        for line in (ROOT / f"{name}.sha256").read_text().splitlines():
            sha, path = line.split()
            if digest((ROOT / path).read_bytes()) != sha:
                raise ArithmeticError("Changed input " + path)


def checks(x, menu):
    if (
        set(x["writer"]["methods"]) != set(chart(menu))
        or len(x["calls"]) != len(chart(menu)) * x["n"]
    ):
        raise ValueError("Check configured method list")
    observed = []
    for a, b in (
        ("native", "full"),
        ("last", "full"),
        ("no_pad", "published"),
        ("one_group", "published"),
    ):
        error, n = drift(x["calls"], a, b)
        observed.append(
            dict(article=x["article"], n=x["n"], first=a, second=b, max_drift=error, changes=n)
        )
        if not np.isfinite(error) or error > 0.5:
            raise ArithmeticError(observed)
    return observed


def smoke(net, ref):
    menu = pilot(32)
    result = run(
        net,
        ref,
        96,
        menu,
        WARM_SEED,
        short=True,
        warm=384,
        show=False,
        chunk=256,
        limit=96,
        dual=True,
        cold=True,
        observe=observe,
    )
    return result, checks(result, menu)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["interface", "pilot"])
    args = parser.parse_args()
    verify_files(args.phase)
    cohort = references("train")
    net, opening = device()
    print("startup", opening, flush=True)
    item, report = smoke(net, cohort[0])
    print("verified", item["peak_total"], item["seconds"], report, flush=True)
    if args.phase == "interface":
        table(SHORT + "_0", [dict(opening=opening, **inventory(item, persist(SHORT, 0, item)))])
        table(SHORT + "_parity", report)
        table(SHORT + "_cost", list(item["writer"]["methods"].values()))
        return
    menu = pilot()
    for ref in cohort[:4]:
        x = run(
            net,
            ref,
            512,
            menu,
            SEED + ref.article,
            observe=observe,
            cold=True,
            chunk=512,
            limit=128,
            dual=True,
        )
        proof = checks(x, menu)
        item_id = ref.article
        record = inventory(x, persist(PILOT, item_id, x))
        table(f"{PILOT}_{item_id}", [dict(opening=opening, **record)])
        table(f"{PILOT}_check_{item_id}", proof)
        print("saved", item_id, record["seconds"], record["sha256"], flush=True)


if __name__ == "__main__":
    main()
