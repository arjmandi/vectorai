"""Commit every policy and physical address independently of the evaluation labels."""

import sys
from time import perf_counter as clock

import numpy as np

from src.azalea_scope import Guard
from src.gardenia_display import build, decode, policy_names
from src.guten import Shelf, check
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .azalea_predict import fetch
from .common import write
from .gardenia_predict import restore as predictions
from .gardenia_read import HOME
from .guten_data import catalog, inputs
from .rooted_data import tab


def selection(split):
    if split == "val":
        return None
    check(split == "test")
    check_seals("GARDENIA-SELECTED")
    (row,) = tab("gardenia_choice")
    check(row["questions"] == "480")
    return row["policy"]


def file(m):
    return HOME / (m["book"] + "-views.npz")


def restore(m, row):
    f = file(m)
    check(row["book"] == m["book"] and row["source"] == m["input"] and digest(f) == row["sha"])
    with np.load(f) as z:
        return dict(z)


def choose(m, r, earlier, chosen):
    start = clock()
    d = predictions(m, r)
    prior = fetch(m, earlier)
    g = Guard.from_shelf(Shelf.build(inputs(m).chunks))
    t = clock()
    decision = build(g, d, prior, chosen)
    stop = clock()
    f = file(m)
    tmp = f.with_suffix(".stage.npz")
    np.savez_compressed(tmp, **decision)
    tmp.replace(f)
    row = dict(
        book=m["book"],
        source=m["input"],
        forecast=r["sha"],
        prior=earlier["sha"],
        policy=chosen or "",
        questions=30,
        methods=len(decision["names"]),
        sets=decision["pieces"].size,
        pieces=len(decision["coords"]),
        setup=t - start,
        seconds=stop - t,
        bytes=f.stat().st_size,
        sha=digest(f),
    )
    x = restore(m, row)
    check(all(np.array_equal(a, x[k]) for k, a in decision.items()))
    proof = x["proof"]
    check(
        (proof[:, :, 5] >= proof[:, :, 8]).all()
        and (proof[:, :, 8] >= proof[:, :, 7]).all()
        and (proof[:, :, 7] >= proof[:, :, 6]).all()
    )
    check(sum(len(views) for *_, views in decode(x, policy_names(chosen))) == row["sets"])
    return row


def main(split):
    chosen = selection(split)
    check_seals(
        "GARDENIA-" + split.upper() + "-FORECASTS",
        "GARDENIA-DECISION-PLAN",
        "GARDENIA-DISPLAY-CODE",
        "GARDENIA-FORECAST-CODE",
        "GARDENIA-SIGNED-CODE",
        "GARDENIA-SIGNED-CHECKS",
        "AZALEA-" + split.upper() + "-SPANS",
        "AZALEA-SELECTED",
        "AZALEA-FORECAST-CODE",
        "AZALEA-DISPLAY-CODE",
        "AZALEA-PATH-CODE",
        "AZALEA-EXACT",
        "AZALEA-SCOPE-CODE",
        "BIND-CORE",
    )
    check(tab("azalea_choice")[0]["policy"] == "joint_exact_100_50__coupled")
    rows = []
    for m, r, old in zip(
        catalog(split),
        tab("gardenia_" + split + "_forecasts"),
        tab("azalea_" + split + "_spans"),
        strict=True,
    ):
        row = choose(m, r, old, chosen)
        print(split, len(rows) + 1, m["book"], row["pieces"], round(row["seconds"], 2), flush=True)
        rows.append(row)
    write("gardenia_" + split + "_displays", rows)
    print(
        "verified", split, len(rows), sum(r["sets"] for r in rows), sum(r["pieces"] for r in rows)
    )


if __name__ == "__main__":
    main(sys.argv[1])
