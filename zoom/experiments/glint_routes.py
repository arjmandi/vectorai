"""Select the vocabulary and stop rules on validation. Reprice the fixed competition in each draw."""

import csv
import gzip
import json
import sys

import numpy as np

from src.data import OUT, RESULTS
from src.glide import decode
from src.glimpse_policy import LAST, interval
from src.glimpse_read import CAPS
from src.glint import MENU, METHODS, apply, optimize, select
from src.portrait import ensure
from src.velocity_store import check_seals

from .common import write
from .glide_routes import compare_fixed, mixtures, panel, take
from .glint_record import unpack
from .reader_replay import compare, records

CHOICE = OUT / "glint-choice.json"


def name(f, v):
    return f + "_" + v


def inputs(split):
    check_seals(
        "GLINT-PLAN",
        "GLINT-GRID",
        "GLINT-RECORD",
        "GLINT-" + split.upper() + "-SCORES",
        "GLIDE-CHOICE",
        "GLIMPSE-CHOICE",
    )
    p, previous = panel(split)
    with gzip.open(RESULTS / f"glint_{split}_scores.csv.gz", "rt") as s:
        r = unpack(csv.DictReader(s))
    ensure(r.items == p.items and set(r.by) == {name(f, v) for f, v in MENU})
    for f in METHODS:
        d = p.by[previous["models"].get(f, f)]
        ensure(all(np.array_equal(a, d[k]) for k, a in r.by[name(f, "all")].items()))
    c = {}
    for book, j, _ in p.items:
        c[book] = max(c.get(book, 0), j)
    n = np.array([c[key[0]] for key in p.items])
    return p, previous, r.by, n


def selection(p, first, n):
    full = first["order_all"]
    rates = {}
    rows = []
    for f, v in MENU:
        k = name(f, v)
        z = optimize(p, first[k], full, f, n)
        gates = z.pop("gates")
        rates[k] = gates
        rows.append(
            dict(
                method=f,
                view=v,
                **{f"at{t}": g for t, g in zip(CAPS[:-1], gates, strict=True)},
                **z,
            )
        )
    a, b = select(rows)
    return dict(
        primary=name(a["method"], a["view"]), filtered=name(b["method"], b["view"]), rules=rates
    ), rows


def challengers(p, previous, first):
    rows, info = mixtures(p, previous)
    weight, utility, budget, count = info
    for f, v in MENU:
        tag = name(f, v)
        d = first[tag]
        full = first["order_all"]
        both = {k: np.column_stack((x[:, :-1], full[k][:, -1])) for k, x in d.items()}
        for j, k in enumerate(CAPS):
            slot = np.where(d["terminal"][:, j], LAST, j)
            report, values = take(p, both, slot)
            rows.append(dict(method=tag, cap=k, **report))
            utility[:, j] = np.maximum(utility[:, j], (weight @ values) / p.books)
    return rows, (weight, utility, budget, count)


def evaluate(p, previous, first, n, plan):
    rows, info = challengers(p, previous, first)
    full = first["order_all"]
    base = full["top"][:, -1]
    reference = p.weights @ base
    titles = list(dict.fromkeys(t[0] for t in p.items))
    reports = []
    books = []
    for f, v in MENU:
        tag = name(f, v)
        a = apply(first[tag], full, f, n, decode(plan["rules"][tag]))
        delta = a["top"] - base
        right = p.weights @ a["top"]
        score = interval(p, right, reference)
        quality = int(score["low"] >= -0.01 and score["delta"] >= -0.005)
        mixed = compare_fixed(info, full, a["model"], right)
        costs = {k: int(a[k].sum()) for k in ("words", "cheap", "late", "checks", "early", "ns")}
        fraction = costs["words"] / full["words"][:, -1].sum()
        reports.append(
            dict(
                method=tag,
                primary=int(tag == plan["primary"]),
                filtered=int(tag == plan["filtered"]),
                queries=p.q,
                correct=int(a["hit"].sum()),
                top=right.mean(),
                rr=(p.weights @ a["rr"]).mean(),
                **costs,
                fraction=fraction,
                losses=int((delta < 0).sum()),
                gains=int((delta > 0).sum()),
                changed=int((a["winner"] != full["winner"][:, -1]).sum()),
                **score,
                quality=quality,
                passes=int(quality and fraction <= 0.5),
                **mixed,
            )
        )
        for i, bid in enumerate(titles):
            b = p.weights[i] > 0
            books.append(
                dict(
                    method=tag,
                    book=bid,
                    queries=int(b.sum()),
                    correct=int(a["hit"][b].sum()),
                    top=right[i],
                    reference=reference[i],
                    **{k: int(a[k][b].sum()) for k in costs},
                )
            )
    return dict(fixed=rows, summary=reports, books=books)


def run(split, export):
    ensure(split in ("val", "test"))
    check_seals("GLINT-ANALYSIS")
    if split == "test":
        check_seals("GLINT-CHOICE", "GLINT-VAL")
    p, old, first, n = inputs(split)
    data = {}
    if split == "val":
        choice, data["menu"] = selection(p, first, n)
        if export:
            ensure(not CHOICE.exists())
            CHOICE.write_text(json.dumps(choice, indent=2) + "\n")
        ensure(json.loads(CHOICE.read_bytes()) == choice)
    else:
        choice = json.loads(CHOICE.read_bytes())
    print(split, choice["primary"], choice["filtered"], flush=True)
    data.update(evaluate(p, old, first, n, choice))
    for k, values in data.items():
        tag = f"glint_{split}_" + k
        if export:
            write(tag, values)
        print(tag, compare(records(tag), values), flush=True)


if __name__ == "__main__":
    ensure(len(sys.argv) == 2 or (len(sys.argv) == 3 and sys.argv[2] == "export"))
    run(sys.argv[1], len(sys.argv) == 3)
