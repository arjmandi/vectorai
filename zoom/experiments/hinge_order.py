"""Commit every window and marker authorization before consulting any specialist signal."""

import json
import time

import numpy as np

from src.clause_data import RESULTS, read
from src.hinge_plan import GRID, LIMITS, TREND, Plan, decide, pair_value, prices, signals
from src.marker_channel import features, forecast
from src.marker_plan import DIVISORS, panels
from src.opinion_buy import order

from .common import write
from .hinge_select import OUT
from .marker_fit import MODEL, stored
from .marker_inputs import cache

RECEIPT = RESULTS / "hinge_orders.npz"


def settings():
    return json.loads(OUT.read_bytes())


def menu(spec):
    alternative = spec["direct"]
    for d in DIVISORS:
        names = (
            GRID
            if d == 16
            else tuple(dict.fromkeys(["complete", "count", *TREND, "primary", alternative]))
        )
        yield d, names


def pair_check(book, pred, bids, view):
    n = len(book.keys)
    idx = np.arange(len(view)).reshape(-1, n)
    for i, r in enumerate(book.rows):
        for j in range(n):
            pos = idx[r, j]
            priority = bids["complete"][pos]
            available = np.flatnonzero(view[pos] & (priority > 0))
            if len(available) < 2:
                continue
            x, y = available[np.argsort(-priority[available], kind="stable")[:2]]
            item = signals({k: pred[k][pos] for k in ("plain", "yes", "no")})
            gain = pair_value(item, book.words[r], LIMITS, x, y)
            first = priority[x]
            second = priority[y]
            together = gain.mean()
            if together < max(first, second) - 1e-10:
                raise ArithmeticError("Second signal reduced working-model value")
            yield dict(
                doc=i,
                claim=j,
                positive=len(available),
                released=view[pos].sum(),
                first=first,
                second=second,
                total=first + second,
                both=together,
                interaction=together - first - second,
                g48=gain[0],
                g112=gain[1],
                g224=gain[2],
            )


def plans():
    b = read("test")
    started = time.perf_counter()
    prep = stored(cache("test"))
    state = forecast(features(b, prep), stored(MODEL))
    groups = panels(b, prep, order(b.text))
    bids = prices(b, state, GRID)
    marker = time.perf_counter()
    spec = settings()
    selected = {}
    records = []

    def append(label, k, d, capacity, a):
        selected["pay_" + label] = a.paid
        selected["show_" + label] = a.shown
        uses = np.bincount(
            np.repeat(np.arange(len(b)), np.diff(b.ptr) * len(b.keys)) * len(b.keys)
            + np.arange(len(a.shown)) % len(b.keys),
            a.shown,
            minlength=len(b) * len(b.keys),
        )
        value = bids["complete"][a.shown]
        records.append(
            dict(
                name=label,
                rule=k,
                divisor=d,
                capacity=capacity,
                paid=a.paid.sum(),
                tokens=prep["tokens"][a.paid].sum(),
                padded=512 * a.paid.sum(),
                markers=a.shown.sum(),
                affected=(uses > 0).sum(),
                many=(uses > 1).sum(),
                max_seen=uses.max(),
                predicted=value.sum(),
                perfect=bids["ideal"][a.shown].sum(),
                count=bids["count"][a.shown].sum(),
            )
        )

    for d, names in menu(spec):
        capacity = sum(g.work.n // d for g in groups)
        requests = decide(groups, prep, state, d, names, bids)
        for k, item in requests.items():
            append(f"{k}_{d}", k, d, capacity, item)
    n = len(prep["text"])
    for k in ("all", "none"):
        append(k, k, 0, n if k == "all" else 0, Plan.empty(prep, k == "all"))
    eligible = selected["show_complete_16"]
    if RECEIPT.exists():
        with np.load(RECEIPT) as f:
            if set(f.files) != set(selected) or any(
                not np.array_equal(f[k], v) for k, v in selected.items()
            ):
                raise ArithmeticError("Authorized work changed")
    else:
        np.savez_compressed(RECEIPT, **selected)
    end = time.perf_counter()
    write("hinge_bills", records)
    write("hinge_pairs", list(pair_check(b, state, bids, eligible)))
    print(
        "plans",
        len(records),
        "seconds",
        round(marker - started, 3),
        round(end - marker, 3),
        flush=True,
    )


def read_orders():
    with np.load(RECEIPT) as f:
        return {k[4:]: Plan(f[k], f["show_" + k[4:]]) for k in f.files if k.startswith("pay_")}


if __name__ == "__main__":
    plans()
