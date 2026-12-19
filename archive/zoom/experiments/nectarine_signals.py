"""Build the decision inputs from unmarked candidates, without loading a paid answer."""

import sys

import numpy as np

from src import mango, quince
from src.guten import check
from src.lychee import path as early
from src.nectarine import HOME, MODES, SIGNALS, observations, openings, path
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .ash_read import population
from .common import tokens, write


def run(stage, action):
    check(action in ("export", "verify"))
    uid = stage.upper()
    check_seals(
        "NECTARINE-PLAN",
        "NECTARINE-COUNTS-PLAN",
        "NECTARINE-RULES-PLAN",
        "NECTARINE-CORE",
        "NECTARINE-SIGNAL-CODE",
        "LYCHEE-" + uid + "-BIDS",
    )
    if action == "verify":
        check_seals("NECTARINE-" + uid + "-SIGNALS")
    data, _ = population(stage)
    raw = observations(mango.reopen(stage), quince.reopen(stage), data.docs, tokens)
    f = early(stage)
    check({r["sha"] for r in table("lychee_" + stage + "_bids")} == {digest(f)})
    with np.load(f) as z:
        ledger = {"first": z["first"]}
    # The complete offer lookup must be possible with only the old first bids.
    cube = openings(raw, ledger)
    check(all(np.isfinite(x).all() for x in cube.values()))
    HOME.mkdir(exist_ok=True, parents=True)
    file = path(stage)
    check(action == "export" or file.exists())
    sha = save(file, raw)
    records = []
    for m, mode in enumerate(MODES):
        for i, (tag, k) in enumerate(SIGNALS):
            x = raw["disagree"][m, i]
            records.append(
                dict(
                    stage=stage,
                    mode=mode,
                    distance=tag,
                    voters=k,
                    n=len(x),
                    identical=int((x == 0).sum()),
                    comparisons=raw["correction"][m].size,
                    tightened=int((raw["correction"][m] > 1e-14).sum()),
                    maximum_gap=raw["correction"][m].max(),
                    mean=x.mean(),
                    max=x.max(),
                    empty=int((raw["risks"][m, 0] != raw["empty_risk"][m]).sum()),
                    sha=sha,
                )
            )
    key = "nectarine_" + stage + "_signals"
    if action == "export":
        write(key, records)
    check(table(key) == [{k: str(v) for k, v in row.items()} for row in records])
    print("verified", stage, action, len(records), sha)


if __name__ == "__main__":
    run(*sys.argv[1:])
