"""Lock terminal-aware stopping policies on validation and replay their prices."""

import csv
import gzip
import json
import sys

import numpy as np

from src.data import OUT, RESULTS
from src.glide import MODES, decode, encode, optimize, route, rule, upper
from src.glimpse_policy import Panel, interval
from src.glimpse_read import CAPS, SELECTORS
from src.portrait import ensure
from src.velocity_store import check_seals

from .common import write
from .glimpse_score import SELECT
from .reader_replay import compare, records

CHOICE = OUT / "glide-choice.json"


def panel(split):
    check_seals(
        "GLIDE-PLAN",
        "GLIDE-GRID",
        "GLIDE-ROUTES",
        "GLIMPSE-CHOICE",
        "GLIMPSE-" + split.upper() + "-SCORES",
    )
    chosen = json.loads(SELECT.read_bytes())
    with gzip.open(RESULTS / f"glimpse_{split}_scores.csv.gz", "rt") as s:
        p = Panel.load(csv.DictReader(s))
    ensure((p.books, p.q) == ((19, 1312) if split == "val" else (15, 949)))
    return p, chosen


def select(p, old):
    settings = {}
    report = []
    for f in SELECTORS:
        tag = old["models"].get(f, f)
        d = p.by[tag]
        v = {"repair": encode(rule(old["stops"][f]))}
        for row in optimize(p, d):
            gates = row.pop("gates")
            v[row["mode"]] = gates
            report.append(
                dict(
                    method=f, **{f"at{k}": w for k, w in zip(CAPS[:-1], gates, strict=True)}, **row
                )
            )
        settings[f] = v
    return settings, report


def take(p, d, level):
    q = np.arange(p.q)
    sel = (q, level)
    top = d["top"][sel]
    metrics = dict(
        queries=p.q,
        correct=int(d["hit"][sel].sum()),
        top=(p.weights @ top).mean(),
        rr=(p.weights @ d["rr"][sel]).mean(),
        distinct=int(d["distinct"][sel].sum()),
        postings=int(d["postings"][sel].sum()),
        words=int(d["words"][sel].sum()),
        fraction=d["words"][sel].sum() / d["words"][:, -1].sum(),
    )
    return metrics, p.weights @ top


def fixed_candidates(p, old):
    rows = []
    for f in SELECTORS:
        d = p.by[old["models"].get(f, f)]
        by = []
        for i, k in enumerate(CAPS):
            slot = np.where(d["terminal"][:, i], len(CAPS) - 1, i)
            row, tot = take(p, d, slot)
            by.append(tot)
            rows.append(dict(method=f, cap=k, **row))
        yield rows[-len(CAPS) :], np.array(by).T


def distribution(p):
    mass = np.eye(p.books)[p.resample].sum(1).astype(int)
    ensure(np.all(mass.sum(1) == p.books))
    return np.vstack((np.ones((1, p.books), int), mass))


def mixtures(p, old):
    weights = distribution(p)
    fixed = list(fixed_candidates(p, old))
    quality = np.stack([weights @ x / p.books for _, x in fixed])
    utility = quality.max(0)
    count = (p.weights > 0).astype(np.int64)
    budgets = weights @ (count @ p.by["history"]["words"])
    return [v for a, _ in fixed for v in a], (weights, utility, budgets, count)


def compare_fixed(info, d, end, values):
    weights, utility, budgets, count = info
    q = np.arange(len(end))
    charges = weights @ (count @ d["words"][q, end])
    frontier = upper(budgets, utility, charges)
    gain = (weights @ values) / len(values) - frontier
    a, b = np.quantile(gain[1:], [0.025, 0.975])
    return dict(frontier=frontier[0], margin=gain[0], bottom=a, ceiling=b, better=int(a > 0.0))


def evaluate(p, old, choices):
    fixed, info = mixtures(p, old)
    results = []
    costs = []
    paired = []
    books = []
    axis = {}
    titles = list(dict.fromkeys(k[0] for k in p.items))
    q = np.arange(p.q)
    full = p.weights @ p.by[old["models"].get(old["full"], old["full"])]["top"][:, -1]
    for f in SELECTORS:
        d = p.by[old["models"].get(f, f)]
        baseline = p.locate(old["models"].get(f, f), **old["stops"][f])
        old_y = d["top"][q, baseline]
        axis[f, "previous"] = p.weights @ old_y
        axis[f, "complete"] = p.weights @ d["top"][:, -1]
        for mode in MODES:
            levels = decode(choices[f][mode])
            end, slot, paid = route(d, levels)
            if mode == "repair":
                ensure(np.array_equal(end, baseline))
                voluntary = d["terminal"][q, baseline] == 0
                ensure(np.all(slot[voluntary] == baseline[voluntary]))
            measure, values = take(p, d, slot)
            axis[f, mode] = values
            value = d["top"][q, slot]
            known = slot == len(CAPS) - 1
            base = d["top"][:, -1]
            ensure(np.array_equal(value[known], base[known]))
            gain = interval(p, values, full)
            at_least = gain["low"] >= -0.01 and gain["delta"] >= -0.005
            mix = compare_fixed(info, d, end, values)
            results.append(
                dict(
                    method=f,
                    mode=mode,
                    **measure,
                    early=int((~known).sum()),
                    checks=int(paid.sum()),
                    losses=int((value < base).sum()),
                    gains=int((value > base).sum()),
                    changed=int((d["winner"][q, slot] != d["winner"][:, -1]).sum()),
                    reference=old["full"],
                    **gain,
                    quality=int(at_least),
                    passes=int(at_least and measure["fraction"] <= 0.5),
                    **mix,
                )
            )
            for j, k in enumerate(CAPS):
                for flag in (0, 1):
                    chosen = (end == j) & (known == flag)
                    costs.append(
                        dict(
                            method=f,
                            mode=mode,
                            cap=k,
                            terminal=flag,
                            queries=int(chosen.sum()),
                            words=int(d["words"][q, end][chosen].sum()),
                            losses=int((chosen & (value < base)).sum()),
                            gains=int((chosen & (value > base)).sum()),
                        )
                    )
            for i, bid in enumerate(titles):
                books.append(
                    dict(
                        method=f,
                        mode=mode,
                        book=bid,
                        queries=int((p.weights[i] > 0).sum()),
                        words=int((p.weights[i] > 0) @ d["words"][q, end]),
                        top=values[i],
                        full=axis[f, "complete"][i],
                    )
                )
    for (f, mode), values in axis.items():
        paired.append(dict(other=f, mode=mode, **interval(p, axis["order", "free"], values)))
    return dict(fixed=fixed, summary=results, stages=costs, paired=paired, books=books)


def main(split, export):
    ensure(split in ("val", "test"))
    p, old = panel(split)
    items = {}
    if split == "val":
        choices, items["menu"] = select(p, old)
        if export:
            ensure(not CHOICE.exists())
            CHOICE.write_text(json.dumps(choices, indent=2) + "\n")
        ensure(json.loads(CHOICE.read_bytes()) == choices)
    else:
        check_seals("GLIDE-CHOICE", "GLIDE-VAL")
        choices = json.loads(CHOICE.read_bytes())
    print("order", choices["order"], flush=True)
    items.update(evaluate(p, old, choices))
    for k, data in items.items():
        tag = f"glide_{split}_" + k
        if export:
            write(tag, data)
        print(tag, compare(records(tag), data), flush=True)


if __name__ == "__main__":
    ensure(len(sys.argv) == 2 or (len(sys.argv) == 3 and sys.argv[2] == "export"))
    main(sys.argv[1], len(sys.argv) == 3)
