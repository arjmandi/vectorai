"""After closure only. Compare the live path with the earlier all-address experiment."""

import sys

import numpy as np

from src import cherry, mango, mint, quince, yew_record
from src.cashew import HOME, Parameters, load
from src.cashew_audit import inspect
from src.guten import check
from src.pansy import PRODUCT
from src.papaya_order import prob
from src.sumac_data import table
from src.tulip import digest
from src.velocity_store import check_seals

from .common import tokens, write


def delta(name, a, b):
    check(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all())
    e = np.abs(a.astype("d") - b)
    count = int((e.reshape(len(a), -1) > 0).any(1).sum()) if len(a) else 0
    return dict(
        signal=name,
        n=len(a),
        values=a.size,
        changed=count,
        different=int((e != 0).sum()),
        max_error=float(e.max(initial=0)),
        mean_error=float(e.sum() / max(1, e.size)),
    )


def previous(stage, docs, asks, z):
    check_seals("YEW-" + stage.upper())
    d = mango.reopen(stage)
    q = quince.reopen(stage)
    y = yew_record.available(stage, docs, asks)
    p = prob(q["source"])
    base, rich, weak = (
        p[quince.NAMES.index(t)] for t in ("blend_75", "gather_field", "rescue_field")
    )
    selected, x = cherry.select(d, base, rich, weak, q["opening"], docs, tokens)
    score = Parameters.load().fit.apply(x)
    i, j = selected.T
    check(np.array_equal(d["ids"], y.ids))
    a = d["choices"][0, i, j]
    b = z["choices"]
    replies = yew_record.reply(stage, 0, y, docs)
    mass = mint.risk(replies)[0][:, :, 1]
    billed = z["credit"] > 0
    raw = replies.raw.reshape(*base.shape, 7)
    same = z["ids"] == d["ids"]
    comparable = same & billed
    same_leader = z["ids"][i, z["leader"]] == d["ids"][i, j]
    rows = [
        delta("addresses", z["ids"], d["ids"]),
        delta("source", z["p"], base),
        delta("leader", z["ids"][i, z["leader"]], d["ids"][i, j]),
        delta("features", z["columns"], x),
        delta("bid", z["offers"], cherry.bid(score)),
        delta("utility", z["utility"], d["scores"][0, i, j]),
        delta("confidence", b[:, :, 2:], a[:, :, 2:]),
        delta("product_same_page", b[same_leader, PRODUCT, :2], a[same_leader, PRODUCT, :2]),
        delta("full_address_mismatch", billed, billed & same),
        delta("full_span", z["raw"][comparable][:, :2], raw[comparable][:, :2]),
        delta("full_scores", z["raw"][comparable][:, 2:], raw[comparable][:, 2:]),
        delta("full_probability", z["peak"][comparable], mass[comparable]),
    ]
    for k, name in enumerate(mango.DECODERS):
        rows.append(
            delta(
                name + "_with_page",
                np.column_stack([z["ids"][i, z["leader"]], b[:, k, :2]]),
                np.column_stack([d["ids"][i, j], a[:, k, :2]]),
            )
        )
    return rows


def execute(act):
    check(act in ("export", "verify"))
    check_seals("CASHEW-AUDIT", "CASHEW-PILOT", "CASHEW-DRIFT-CODE")
    f = HOME / "pilot-run.npz"
    (r,) = table("cashew_pilot_audit")
    check(digest(f) == r["sha"])
    with np.load(f) as arc:
        z = dict(arc)
    docs, asks = load("pilot")
    inspect(z, docs, asks, tokens, 13)
    rows = previous("pilot", docs, asks, z)
    name = "cashew_pilot_drift"
    if act == "export":
        write(name, rows)
    check(table(name) == [{k: str(v) for k, v in x.items()} for x in rows])
    print(act, len(rows), rows[7], rows[9], flush=True)


if __name__ == "__main__":
    execute(*sys.argv[1:])
