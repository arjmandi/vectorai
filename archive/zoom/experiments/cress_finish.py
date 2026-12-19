"""Commit every visible address and bill before importing a grade."""

import sys
from time import perf_counter as clock

import numpy as np

from src.cress_access import books
from src.cress_finish import BILL, PAID, execute, exposures, menu
from src.cress_kg import enumerate_paths
from src.cress_order import NAMES, mixture
from src.cress_store import address, open_book, table
from src.guten import check
from src.poppy_decision import decide
from src.thyme import INPUTS, grid
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def check_cost(q, archive, mask, selection, j):
    """Read each member of the paid set explicitly, then enumerate its feasible paths."""
    m = menu()
    c = m.choices[2 * j]
    buyer = archive.account()
    value = np.full(len(q.groups), -np.inf)
    for i in np.flatnonzero(mask):
        reply = buyer.buy(i)
        if c.reader == "predicted":
            z = reply.post @ mixture(c.plan.goal)[0]
        elif c.reader == "clip24":
            z = np.minimum(24, reply.measurements[:, PAID.index("answer")])
        else:
            z = reply.measurements[:, PAID.index("unique_answer")]
        value[q.groups == i] = z
    paths = enumerate_paths(q.edges)
    p = value[paths].sum(1)
    check(np.isfinite(p).any() and np.array_equal(paths[p.argmax()] - q.starts, selection[2 * j]))
    direct = [value[sl].argmax() for sl in q.intervals()]
    check(np.array_equal(direct, selection[2 * j + 1]))
    return len(buyer.order), sum(int(q.inputs[k]) for k in buyer.order), buyer.outputs


def check_length(q, archive, selection, rows):
    raw = archive.measurements[:, [PAID.index(k) for k in INPUTS]]
    keys, v = grid(raw)
    values = v[:, [keys.index(k) for k in ("normalized_clip24", "distinct")]]
    actual = decide([values[h] for h in q.intervals()], q.edges)
    check(np.array_equal(actual, selection[rows]))


def book(index, records, data):
    m = menu()
    length = np.flatnonzero([z.plan.kind == "all" and z.reader != "predicted" for z in m.choices])
    check(len(length) == 4)
    draws = np.random.default_rng([6733, int(index)]).choice(len(m.refs), size=30, replace=False)
    choices = []
    bills = []
    audit = 0
    for i, (q, archive, paid) in enumerate(exposures(index, records, data)):
        select, cost = execute(q, archive, paid)
        check_length(q, archive, select, length)
        j = draws[i]
        a = check_cost(q, archive, paid.paid[m.refs[j]], select, j)
        check(np.array_equal(cost[m.refs[j], -3:], a))
        audit += 1
        choices.append(select)
        bills.append(cost)
    return dict(
        pick=np.stack(choices), bill=np.stack(bills), columns=BILL, names=m.names, owner=m.refs
    ), audit


def main(split, action):
    check(split in ("val", "test") and action in ("export", "verify"))
    m = menu()
    check_seals(
        "CRESS-FINISH-PLAN",
        "CRESS-FINISH-CODE",
        "CRESS-ORDER-PLAN",
        "CRESS-ORDER-CODE",
        "CRESS-" + split.upper() + "-ORDERS",
        "CRESS-KG-CODE",
        "CRESS-ACCESS-CODE",
        "THYME-CODE",
        "POPPY-DECISION-CODE",
    )
    key = split + "_commit"
    rows = []
    for j, ((r, run, records), st) in enumerate(
        zip(books(split), table(split + "_orders"), strict=True)
    ):
        t = clock()
        check(st["book"] == r["book"] and st["forecast"] == run["sha"])
        data = open_book(st, "orders")
        check(tuple(data["names"]) == NAMES)
        out, n = book(r["book"], records, data)
        elapsed = clock() - t
        file = address(r["book"], "finish")
        if action == "verify":
            check(file.exists())
        sha = save(file, out)
        rows.append(
            dict(
                split=split,
                book=r["book"],
                orders=st["sha"],
                questions=len(records),
                schedules=len(m.plans),
                methods=len(m.choices),
                audited=n,
                length=4 * n,
                seconds=elapsed,
                bytes=file.stat().st_size,
                sha=sha,
            )
        )
        print(
            "verified",
            split,
            j + 1,
            r["book"],
            n,
            round(elapsed, 3),
            file.stat().st_size,
            flush=True,
        )
    if action == "export":
        write("cress_" + key, rows)
    for x, y in zip(rows, table(key), strict=True):
        check(x.keys() == y.keys() and all(k == "seconds" or str(v) == y[k] for k, v in x.items()))
    print("verified", action, split, len(rows), sum(x["audited"] for x in rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
