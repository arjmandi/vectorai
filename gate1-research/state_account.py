"""Additional reconstruction, debit and first-failure checks after the projection ablation."""

import json

import numpy as np
from front_read import SHEET
from front_write import RATES
from qa_report import draws, gain
from state_report import SEED, collect
from state_run import ARMS
from surface_fit import ROOT

from common import save_json


def account(rows, cap):
    docs = [r for r in rows if r["cap"] == cap]
    paid = [r for r in json.loads(SHEET.read_text())["rows"] if r["cap"] == cap]
    if [(r["i"], r["uid"]) for r in docs] != [(r["i"], r["uid"]) for r in paid]:
        raise ValueError("Source order mismatch")
    receipts = [r["arms"]["checked"] for r in paid]
    debit = {
        k: sum(r["rate"][k] for r in receipts)
        for k in ("header", "regions", "signs", "rounding", "padding")
    }
    if (
        8 * (debit["header"] + debit["regions"] + debit["padding"])
        + debit["signs"]
        + debit["rounding"]
        != 8 * len(docs) * cap
    ):
        raise ValueError("Missing storage")
    w = draws([x["group"] for x in docs], SEED + cap)
    center = w @ np.array([x["center"] for x in docs], float)
    scores = {}
    for k in ARMS:
        sse = w @ np.array([r["outcomes"][k]["old"]["sse"] for r in docs], float)
        scores[k] = 100 * np.sqrt(sse / center)
    intervals = gain(scores, "field", [k for k in ARMS if k != "field"], -1, len(RATES))
    example = {}
    for r in docs:
        x = r["outcomes"]["field"]
        for key in ("old", "new"):
            a = x[key]
            if a["failure"] and key not in example:
                example[key] = dict(i=r["i"], version=r["version"], failure=a["failure"])
    return dict(
        cap=cap,
        packets=len(docs),
        encoder_s=sum(r["encoder_s"] for r in paid),
        fit_s=sum(r["pre_s"] + r["encode_s"] for r in receipts),
        bytes=cap * len(docs),
        **debit,
        reconstruction=intervals,
        first_miss=example,
    )


if __name__ == "__main__":
    rows = collect()
    save_json(ROOT / "state-debit.json", dict(rates=[account(rows, cap) for cap in RATES]))
