"""Commit every specialist request before any local specialist response is read."""

import hashlib
import json
import time

import numpy as np

from src.clause_data import RESULTS, read
from src.marker_channel import binned, features, forecast, revise
from src.marker_plan import DIVISORS, UNITS, all_plans, panels, random_plan
from src.opinion_buy import order

from .common import write
from .marker_fit import MODEL, SPEC, full_paid, stored
from .marker_inputs import AREA, cache

PURCHASE = RESULTS / "marker_orders.npz"
RANDOM = 128


def policy():
    return json.loads(SPEC.read_bytes())


def plan(book, prep, spec, forecasted):
    g = panels(book, prep, order(book.text))
    total = len(prep["text"])
    n = prep["lower"].size
    scheduled = {}
    prices = {}
    records = []
    traces = []
    bills = []
    for d in DIVISORS:
        start = time.perf_counter()
        received, shown, threshold, s, trace = all_plans(g, prep, forecasted, spec["prior"], d)
        runtime = time.perf_counter() - start
        records += s
        traces += trace
        prices[f"t{d}"] = threshold
        for k, r in received.items():
            scheduled[f"{k}_{d}"] = r
            bills.append(
                dict(
                    divisor=d,
                    method=k,
                    paid=r.sum(),
                    capacity=sum(v.work.n // d for v in g),
                    fraction=r.mean(),
                    markers=shown[k].sum(),
                    released=shown[k].mean(),
                    padded=r.sum() * 512,
                    tokens=prep["tokens"][r].sum(),
                    all_rules_s=runtime,
                )
            )
    for j in range(RANDOM):
        scheduled[f"random{j}"] = random_plan(g, total, n, 8, 10981 + j)[0]
    write("marker_certificate_test", records)
    write("marker_curve", traces)
    write("marker_bills", bills)
    scheduled["all"] = np.ones(total, bool)
    scheduled["none"] = np.zeros(total, bool)
    if PURCHASE.exists():
        with np.load(PURCHASE) as f:
            if set(f.files) != set(scheduled) or not all(
                np.array_equal(f[k], v) for k, v in scheduled.items()
            ):
                raise ArithmeticError("Different window orders")
    else:
        np.savez_compressed(PURCHASE, **scheduled)
    np.savez(AREA / "fee-test.npz", **prices)
    print(
        "decisions", len(scheduled), hashlib.sha256(PURCHASE.read_bytes()).hexdigest(), flush=True
    )
    return g, scheduled


def exposed(panels, order):
    visible = np.zeros(sum(len(q.markers) for q in panels), bool)
    for q in panels:
        visible[q.markers] = q.work.ready(order[q.slots])
    return visible


def answer(profile, model, forecasted, first, post, seen, signal):
    p = forecasted[first].copy()
    if post == "continuous":
        p[seen] = revise(profile.take(seen), model, signal[seen])
    elif post == "binned":
        p[seen] = binned(p[seen], forecasted["yes"][seen], forecasted["no"][seen], signal[seen])
    else:
        raise ValueError("Check updating rule")
    return p


def check():
    book = read("test")
    data = stored(cache("test"))
    model = stored(MODEL)
    spec = policy()
    x = features(book, data)
    result = forecast(x, model)
    sets, all_orders = plan(book, data, spec, result)
    b = full_paid(book)
    # A restricted answer can be reconstructed by taking the unexposed prior and the
    # exposed *local* update only. We separately test arbitrary contamination.
    if not b.size:
        raise ArithmeticError("Empty work")
    table = []
    values = {}
    for post in ("continuous", "binned"):
        truth = answer(x, model, result, spec["prior"], post, np.ones(len(b), bool), b)
        values[post] = truth
        for key in [
            "none",
            "all",
            *(f"{k}_8" for k in UNITS),
            *(f"primary_{d}" for d in DIVISORS if d != 8),
            "random0",
        ]:
            seen = exposed(sets, all_orders[key])
            masked = np.where(seen, b, np.nan)
            partial = answer(x, model, result, spec["prior"], post, seen, masked)
            expected = np.where(seen, truth, result[spec["prior"]])
            drift = np.max(np.abs(partial - expected))
            gap = np.count_nonzero(
                (partial >= spec["thresholds"]["primary"])
                != (expected >= spec["thresholds"]["primary"])
            )
            if drift > 1e-10 or gap:
                raise ArithmeticError("Unpurchased values affected a local decision")
            table.append(
                dict(
                    update=post,
                    method=key,
                    available=int(seen.sum()),
                    unavailable=int((~seen).sum()),
                    error=drift,
                    decisions=gap,
                )
            )
    write("marker_poison", table)
    np.savez(AREA / "resolved-test.npz", before=result[spec["prior"]], sign=data["sign"], **values)
    print("masked", len(table), max(r["error"] for r in table), flush=True)


if __name__ == "__main__":
    check()
