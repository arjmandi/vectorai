"""Reproduce the passage-level dimension savings from counts alone."""

import sys

import numpy as np

from src.acorn import LIMITS
from src.pine_data import receipt
from src.rowan import check
from src.velocity_store import check_seals

from .common import write


def summarize(rows):
    a = {k: np.array([int(r[k]) for r in rows]).reshape(-1, len(LIMITS)) for k in rows[0]}
    n = len(a["width"])
    monotone = (
        "raw",
        "nonempty",
        "ordered",
        "bags",
        "rank",
        "vocab",
        "highest",
        "pivot_bits",
        "blocks",
    )
    check(
        np.all(a["width"] == np.array(LIMITS))
        and np.all(a["passage"] == np.arange(n)[:, None])
        and np.all(a["audited"] == (np.arange(n)[:, None] < 64))
    )
    check(
        all((np.diff(a[k], axis=1) >= 0).all() for k in monotone)
        and all((np.diff(a[k], axis=1) == 0).all() for k in ("article", "positions"))
    )
    check(
        np.all(a["rank"] <= a["bags"])
        and np.all(a["bags"] <= a["ordered"])
        and np.all(a["ordered"] <= a["nonempty"])
        and np.all(a["nonempty"] <= a["raw"])
    )
    check(
        (a["rank"] >= a["blocks"]).all() and (a["rank"][:, 0] == a["bags"][:, 0]).all()
        if (a["highest"][:, 0] <= 1).all()
        else (a["rank"] >= a["blocks"]).all()
    )
    z = np.minimum(a["width"], a["positions"])
    check(np.array_equal(a["raw"], z * a["positions"] - z * (z - 1) // 2))
    out = []
    for j, w in enumerate(LIMITS):
        count = int((a["rank"][:, j] > 0).sum())
        t = {k: int(a[k][:, j].sum()) for k in ("positions", *monotone)}
        rank = t["rank"] - count
        bags = t["bags"] - count
        spans = t["nonempty"] - count
        check(rank > 0 and bags >= rank)
        ix = a["rank"][:, j] > 1
        factor = (a["bags"][ix, j] - 1) / (a["rank"][ix, j] - 1)
        p10, p50, p90 = np.quantile(factor, [0.1, 0.5, 0.9])
        out.append(
            dict(
                width=w,
                passages=n,
                articles=len(set(a["article"][:, 0])),
                eligible=count,
                **{k: v for k, v in t.items() if k not in ("vocab", "highest", "pivot_bits")},
                empty=t["raw"] - t["nonempty"],
                repeated=t["nonempty"] - t["ordered"],
                same_bag=t["ordered"] - t["bags"],
                dependent=t["bags"] - t["rank"],
                free_spans=spans,
                free_bags=bags,
                free_f1=rank,
                raw_ratio=spans / rank,
                bag_ratio=bags / rank,
                endpoint_coordinates=2 * t["positions"],
                endpoint_ratio=rank / (2 * t["positions"]),
                p10=p10,
                median=p50,
                p90=p90,
                defined=int(ix.sum()),
                halved=int((factor >= 2).sum()),
                audited=int(a["audited"][:, j].sum()),
                max_words=int(a["highest"][:, j].max()),
                bits=int(a["pivot_bits"][:, j].max()),
            )
        )
    return out


def run(stage):
    check_seals("ACORN-ALL", "ACORN-PILOT", "ACORN-CORE", "ACORN-REPORT-CODE")
    rows = receipt("acorn_all")
    pilot = receipt("acorn_pilot")
    check(rows[: len(pilot)] == pilot and len(pilot) == 8 * len(LIMITS))
    values = summarize(rows)
    check(values[-1]["articles"] == 48)
    if stage == "report":
        write("acorn_summary", values)
    else:
        check(
            stage == "verify"
            and receipt("acorn_summary") == [{k: str(v) for k, v in x.items()} for x in values]
        )
    for r in values:
        print(r["width"], r["free_bags"], r["free_f1"], r["bag_ratio"], r["raw_ratio"])


if __name__ == "__main__":
    run(sys.argv[1])
