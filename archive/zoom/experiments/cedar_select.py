"""Choose an observation policy on the 16 validation books only."""

import json
import sys
from itertools import product

import numpy as np

from src.birch import BASE as TEACHER
from src.cedar import (
    BASE,
    CREDITS,
    FAMILIES,
    LOOKUP,
    MAX,
    PRICES,
    RULES,
    SIGNALS,
    TEMPERATURES,
    Rule,
    acquire,
    prefixes,
    trace,
)
from src.data import OUT, RESULTS
from src.grove import SOURCE
from src.guten import check
from src.pool import METHODS
from src.velocity_store import check_seals

from .birch_select import cost
from .common import write
from .pool_grade import path, views
from .pool_select import budget
from .reader_replay import records
from .veto_views import arrays

GOAL = 700
FILE = OUT / "cedar-choice.json"


def dataset(split):
    check(split in ("val", "test"))
    check_seals(
        "POOL-" + split.upper() + "-HITS",
        "POOL-GRADE-CODE",
        "POOL-SELECT-CODE",
        "BIRCH-SELECT-CODE",
        "BIRCH-CODE",
        "DEFER-CORE",
        "CEDAR-CORE",
        "CEDAR-PLAN",
    )
    if split == "test":
        check_seals("CEDAR-CHOICE")
    d = views(split)
    m = METHODS.index(SOURCE)
    b = budget(d, m)
    s, t = (d[k][:, m].reshape(-1, 32) for k in ("initial", "reply"))
    hits = arrays(path(split))["hits"][:, m].reshape(-1, 33, 3)
    check(s.shape == t.shape == (len(hits), 32) and len(hits) == (480 if split == "val" else 1800))
    check(hits.dtype == bool and (np.diff(hits.astype(int), axis=-1) >= 0).all())
    work = cost(b, d["bill"][:, m], TEACHER)
    return s, t, b, hits, work


def causal(rule, s, t, b, m, observe=None):
    calls = []
    seen = np.zeros(s.shape, bool)

    def ask(i, j):
        check(i.ndim == 1 and i.shape == j.shape and len(i) > 0)
        check(not seen[i, j].any() and len(set(zip(i, j, strict=True))) == len(i))
        seen[i, j] = True
        calls.append(len(i))
        return t[i, j]

    purchase = acquire(rule, s, ask, m, observe)
    n = purchase.counts
    r = purchase.turns.max(1)
    check(
        int(r.max()) == len(calls) and sum(calls) == n.sum() and np.array_equal(seen, purchase.seen)
    )
    check(np.array_equal(purchase.order, b.order) and n.max() <= MAX)
    check(
        np.array_equal(
            np.take_along_axis(seen, b.order, axis=1), np.arange(32)[None, :] < n[:, None]
        )
    )
    check(np.array_equal(purchase.score[~seen], s[~seen]))
    check(
        np.array_equal(
            np.take_along_axis(purchase.score, b.order, 1),
            np.where(np.arange(32)[None, :] < n[:, None], b.t, b.s),
        )
    )
    return n, r


def rank(row):
    ok = row["pass_quality"]
    return (
        not ok,
        0 if ok else -row["hits"],
        row["tokens"],
        -row["hits"],
        row["rounds"],
        row["order"],
    )


def select():
    s, t, b, hits, work = dataset("val")
    states = [x for _, x in prefixes(s, t)]
    table = []
    for args in product(FAMILIES, TEMPERATURES, SIGNALS, CREDITS):
        n, r = trace(Rule(*args, PRICES[0]), states, BASE)
        for j, price in enumerate(PRICES):
            rule = Rule(*args, price)
            k, turns = causal(rule, s, t, b, BASE)
            check(np.array_equal(n[:, j], k) and np.array_equal(r[:, j], turns))
            ix = np.arange(len(s)), k
            h = hits[ix]
            a, mid, end = h.sum(0).tolist()
            check(rule == RULES[len(table)])
            table.append(
                dict(
                    method=rule.name,
                    order=len(table),
                    **vars(rule),
                    bins=BASE,
                    short=a,
                    mid=mid,
                    long=end,
                    hits=int(h.sum()),
                    pass_quality=int(h.sum() >= GOAL),
                    skipped=int((k == 0).sum()),
                    reads=int(k.sum()),
                    rounds=int(turns.sum()),
                    tokens=int(b.cost[ix].sum()),
                    macs=int(work[ix].sum()),
                )
            )
    check(len(table) == 1836)
    best = min(table, key=rank)
    selected = [min((x for x in table if x["family"] == k), key=rank) for k in FAMILIES]
    for x in table:
        x.update(selected=int(x in selected), primary=int(x is best))
    result = dict(
        bins=BASE, goal=GOAL, choices=[x["method"] for x in selected], primary=best["method"]
    )
    return table, result


def choices():
    check_seals("CEDAR-CHOICE", "CEDAR-SELECT-CODE")
    d = json.loads(FILE.read_bytes())
    check(d["bins"] == BASE and d["goal"] == GOAL and d["primary"] in d["choices"])
    options = [LOOKUP[n] for n in d["choices"]]
    check(tuple(k.family for k in options) == FAMILIES)
    return options, LOOKUP[d["primary"]]


def main(verify):
    check_seals("CEDAR-PLAN", "CEDAR-CORE", "CEDAR-SELECT-CODE")
    if verify:
        check_seals("CEDAR-CHOICE")
    key = "cedar_validation"
    rows, data = select()
    if not verify:
        check(not (RESULTS / (key + ".csv")).exists() and not FILE.exists())
        write(key, rows)
        with FILE.open("x") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
    check(records(key) == [{k: str(v) for k, v in x.items()} for x in rows])
    check(json.loads(FILE.read_bytes()) == data)
    print("verified", len(rows), data)


if __name__ == "__main__":
    check(sys.argv[1:] in (["select"], ["verify"]))
    main(sys.argv[1] == "verify")
