"""Replay the three locked choices and the complete fixed frontier, then seal."""

import sys

import numpy as np

from src.data import OUT
from src.defer import acquire, fixed, itinerary, resolve
from src.guten import check, nested
from src.guten_acquire import MENU, scores
from src.guten_inspect import divide
from src.velocity_store import check_seals

from .defer_val import choices
from .guten_data import catalog
from .guten_forecast import load
from .guten_reveal import join
from .reader_replay import records
from .veto_views import arrays, save

FILE = OUT / "defer-views.npz"
FIXED = np.array([MENU.index("zero"), *[MENU.index("prior" + str(i)) for i in range(1, 33)]])
REF = MENU.index("choose_cap2")


def methods():
    rules, primary = choices()
    return [*rules, *[fixed(k) for k in range(33)]], primary


def grade(chosen, initial, t, rule):
    # Repeated access is for audit only.
    for r, ord_ in enumerate(chosen.order):

        def answer(i, idx=r, rank=ord_):
            return t[idx, rank[i]]

        n, ends = itinerary(rule, initial[r, ord_], answer)
        check(n == chosen.counts[r])
        turn = np.zeros(len(ord_), "i4")
        start = 0
        for num, b in enumerate(ends, 1):
            turn[ord_[start:b]] = num
            start = b
        check(np.array_equal(turn, chosen.turns[r]))


def select(rule, initial, charge):
    seen = np.zeros_like(initial, "i1")

    def fetch(i, j):
        check(not seen[i, j].any())
        seen[i, j] = 1
        return charge(i, j)

    p = acquire(rule, initial, fetch)
    check(np.array_equal(seen, p.seen))
    return p


def display(z, n, s, purchase):
    def take(i, j, budget):
        result = []
        for r, v, y in zip(i, j, budget, strict=True):
            tag = "shape_reply_" if purchase.seen[r, v] else "shape_syntax_"
            result.append(divide(z[tag + "extent"][r, v], z[tag + "mass"][r, v], y))
        return result

    y = resolve(z["left"], z["right"], n, purchase.score, take)
    check(nested(y.starts, n).all() and s.shape == purchase.score.shape)
    return y


def one(z, b, n, old, policies):
    s = scores(z, "initial")
    check(s.shape == (30, 32))

    def request(i, j):
        return 0.5 * z["read_middle"][i, j] + 0.5 * z["read_rank"][i, j]

    returned = []
    for rule in policies:
        used = select(rule, s, request)
        x = display(z, n, s, used)
        returned.append(
            dict(
                turn=used.turns.astype("i1"),
                span=x.turns.astype("i1"),
                steps=x.steps.astype("i1"),
                starts=x.starts,
                gain=x.gains,
            )
        )
    t = scores(z, "read")
    result = dict(initial=s, reply=t, **join(returned))
    audit(result, b, old, policies)
    return result


def audit(result, b, old, policies):
    s = result["initial"]
    t = result["reply"]
    check(s.shape == t.shape == (30, 32))

    def request(i, j):
        return t[i, j]

    for j, rule in enumerate(policies):
        purchase = select(rule, s, request)
        grade(purchase, s, t, rule)
        check(np.array_equal(purchase.turns, result["turn"][j]))
        where = np.arange(len(s)), FIXED[purchase.counts]
        for k in ("starts", "gain"):
            check(np.array_equal(result[k][j], old[k][b][where]))
        # The independent eager reference purchases exactly this prefix and
        # calculates every syntax reply after the final purchase.
        check(
            np.array_equal(
                old["charge"][b][where], (old["bill"][b] * purchase.seen[:, :, None]).sum(axis=1)
            )
        )
        advances = result["span"][j]
        check((advances >= 0).all() and (advances.max(1) + 1 == result["steps"][j]).all())
        check((np.sort(np.where(advances > 0, advances, 33), axis=1)[:, 0] <= 1).all())


def check_view():
    check_seals(
        "DEFER-PLAN",
        "DEFER-CORE",
        "DEFER-VAL-CODE",
        "DEFER-VIEWS-CODE",
        "GUTEN-TEST-ORDERS",
        "GUTEN-ACQUIRE",
        "GUTEN-INSPECT",
        "GUTEN-FORECAST",
        "GUTEN-TEST-FORECASTS",
    )
    return arrays(OUT / "guten-test-orders.npz")


def run(stage):
    old = check_view()
    policies, _ = methods()
    if stage != "export":
        check_seals("DEFER-VIEWS")
    if stage == "verify":
        x = arrays(FILE)
        check(np.array_equal(x["book"], old["book"]) and len(x["book"]) == 60)
        for b in range(60):
            audit({k: v[b] for k, v in x.items()}, b, old, policies)
        print("verified payments, choices and addresses", 60 * 30 * len(policies))
        return
    cases = []
    schedule = records("guten_test_forecasts")
    for b, m in enumerate(catalog("test")):
        z, info = load(m)
        check(info["book"]["sha"] == schedule[b]["sha"])
        check(np.array_equal(z["reader_work"], old["bill"][b]))
        book = int(m["book"])
        check(book == old["book"][b])
        cases.append(dict(book=book, **one(z, b, int(m["words"]), old, policies)))
        print("verified", book, b + 1)
    save(stage == "rebuild", FILE, join(cases))


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["rebuild"], ["verify"]))
    run(sys.argv[1])
