"""Freeze entire displays before reading the matching evidence."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.azalea_scope import Guard
from src.guten import Shelf
from src.magnolia_display import build, decode, policy_names
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import catalog, inputs, require
from .magnolia_inputs import STORE as HOME
from .magnolia_predict import fetch
from .rooted_data import tab


def selection(split):
    if split == "val":
        return None
    if split != "test":
        raise ValueError(split)
    check_seals("MAGNOLIA-SELECTED")
    record = tab("magnolia_choice")
    require(len(record) == 1 and record[0]["questions"] == "480")
    return record[0]["policy"]


def file(m):
    return HOME / (m["book"] + "-views.npz")


def restore(m, row):
    f = file(m)
    require(row["book"] == m["book"] and row["source"] == m["input"] and digest(f) == row["sha"])
    with np.load(f) as z:
        return dict(z)


def choose(m, r, chosen):
    start = clock()
    f = file(m)
    checkpoint = f.with_suffix(".json")
    if checkpoint.exists():
        row = json.loads(checkpoint.read_bytes())
        require(row["forecast"] == r["sha"] and row["diagnostic"] == int(bool(chosen)))
        previous = restore(m, row)
        require(np.array_equal(previous["names"], policy_names(chosen)))
        require(row["policy"] == (chosen or ""))
        return row
    d = fetch(m, r)
    guard = Guard.from_shelf(Shelf.build(inputs(m).chunks))
    t = clock()
    decision = build(guard, d, chosen)
    stop = clock()
    tmp = f.with_suffix(".stage.npz")
    np.savez_compressed(tmp, **decision)
    tmp.replace(f)
    row = dict(
        book=m["book"],
        source=m["input"],
        forecast=r["sha"],
        diagnostic=int(bool(chosen)),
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
    require(all(np.array_equal(a, x[k]) for k, a in decision.items()))
    proof = x["proof"]
    require(
        (proof[:, :, 5] >= proof[:, :, 8]).all()
        and (proof[:, :, 8] >= proof[:, :, 7]).all()
        and (proof[:, :, 7] >= proof[:, :, 6]).all()
    )
    require(sum(len(views) for *_, views in decode(x, policy_names(chosen))) == row["sets"])
    temp = checkpoint.with_suffix(".stage.json")
    temp.write_text(json.dumps(row))
    temp.replace(checkpoint)
    return row


def main(split):
    chosen = selection(split)
    check_seals(
        "MAGNOLIA-" + split.upper() + "-SPANS",
        "MAGNOLIA-DECISION",
        "MAGNOLIA-DISPLAY-CODE",
        "AZALEA-DISPLAY-CODE",
        "AZALEA-PATH-CODE",
        "AZALEA-EXACT",
        "AZALEA-SCOPE-CODE",
        "BIND-CORE",
    )
    rows = []
    for m, r in zip(catalog(split), tab("magnolia_" + split + "_spans"), strict=True):
        row = choose(m, r, chosen)
        print(split, len(rows) + 1, m["book"], row["pieces"], round(row["seconds"], 2), flush=True)
        rows.append(row)
    write("magnolia_" + split + "_displays", rows)
    print(
        "verified", split, len(rows), sum(r["sets"] for r in rows), sum(r["pieces"] for r in rows)
    )


if __name__ == "__main__":
    main(sys.argv[1])
