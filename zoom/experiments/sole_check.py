"""A matched engineering test of the independent-marker alternative."""

import csv
import sys
from time import perf_counter as clock

import numpy as np

from experiments.sole_read import SETTINGS, TOL, write
from src.claim_sheet import Topics
from src.clause_data import CACHE, RESULTS, read
from src.sheet_controls import CAPS, expected_sign
from src.sole import make_terms
from src.sole_independent import Additive

PLANS = dict(
    general=SETTINGS,
    fast=SETTINGS,
    verify=dict(SETTINGS, nodes=65535),
    one=dict(steps=6, nodes=1, tol=TOL, screens=0, per_topic=False),
)
READERS = ("shared", "external", "lexical")


def source(part, model):
    with np.load(CACHE / f"calibrated-{model}-{part}.npz") as f:
        data = {k: f[k] for k in ("p", "q", "mentioned", "guess", "positive")}
    with np.load(CACHE / f"sole_{model}_{part}.npz") as x:
        saved = dict(zip(x["names"], x["displays"], strict=True))
    return data, saved


def single(x, b, d, label, rule):
    r = b.rows[d]
    method, bonus = label.split("_")
    start = clock()
    w = expected_sign(x["guess"][d], x["mentioned"][d], x["positive"][d])
    u, v, s, t, _ = make_terms(x["p"][r], x["q"][r], x["mentioned"][d], w, method)
    weights = s + float(bonus) * t
    if rule == "general" or method != "independent":
        sheet = Topics(u, v, b.words[r])
    else:
        if not np.array_equal(u, v):
            raise ArithmeticError("Dependent rows in the additive solver")
        sheet = Additive(u, b.words[r])
    built = clock() - start
    lock = None
    fits = []
    for cap in reversed(CAPS):
        f = sheet.optimize(weights, cap, lock, **PLANS[rule])
        fits.append(f)
        lock = np.where(f.mask, 0, -1).astype("i")
    out = np.stack([f.mask for f in reversed(fits)])
    total = clock() - start
    if np.any(out @ b.words[r] > CAPS) or np.any(out[:-1] & ~out[1:]):
        raise ArithmeticError("Not a nested set of excerpts")
    if np.max(np.abs(sheet.value(out, weights) - [f.value for f in reversed(fits)])) > 1e-8:
        raise ArithmeticError("Scored a different display")
    item = dict(
        doc=d,
        method=label,
        rule=rule,
        setup=built,
        time=total,
        work=sum(f.nodes for f in fits),
        gap=max(f.gap for f in fits),
        failed=sum(int(f.gap > TOL + 1e-10) for f in fits),
    )
    return out, item, sheet, weights


def compare(x, b, d, label, rule, orig):
    display, item, board, w = single(x, b, d, label, rule)
    z = display != orig
    diff = board.value(display, w) - board.value(orig, w)
    return display, dict(
        **item,
        changed=int(z.any(1).sum()),
        edits=int(z.sum()),
        delta=diff.sum(),
        error=np.abs(diff).max(),
    )


def repair(name):
    rows = []
    for part in ("dev", "test"):
        b = read(part)
        _ = b.words
        for model in READERS if part == "test" else READERS[:1]:
            x, saved = source(part, model)
            with (RESULTS / f"sole_cost_{model}_{part}.csv").open() as f:
                bad = [v for v in csv.DictReader(f) if int(v["failed"])]
            for v in bad:
                d, label = int(v["doc"]), v["method"]
                new, summary = compare(x, b, d, label, "verify", saved[label][:, b.rows[d]])
                print(part, model, label, d, summary["gap"], summary["changed"], flush=True)
                entry = dict(part=part, model=model, previous=v["gap"], **summary)
                rows.append(entry)
                np.save(CACHE / f"check-{part}-{model}-{d}-{label}.npy", new)
    write(name, rows)


def paired(model):
    b = read("test")
    _ = b.words
    x, saved = source("test", model)
    label = "independent_0.5"
    old = saved[label]
    work = []
    rules = ["general", "fast", "one"]
    # Fixed warmup on the first input, discarded.
    for rule in rules:
        single(x, b, 0, label, rule)
    for rep in range(2):
        outputs = {k: [] for k in rules}
        for d, r in enumerate(b.rows):
            current = rules if (d + rep) % 2 == 0 else list(reversed(rules))
            for rule in current:
                out, entry = compare(x, b, d, label, rule, old[:, r])
                outputs[rule].append(out)
                work.append(dict(repeat=rep, **entry))
            print(model, rep, d, flush=True)
        for k, views in outputs.items():
            dest = CACHE / f"check-{model}-{k}.npy"
            matrix = np.concatenate(views, -1)
            if rep == 0:
                np.save(dest, matrix)
            else:
                np.testing.assert_array_equal(matrix, np.load(dest))
    write(f"sole_checks_{model}", work)


if __name__ == "__main__":
    if sys.argv[1:] == ["repair"]:
        repair("sole_repair")
    elif sys.argv[1:] == ["paired"]:
        for m in READERS:
            paired(m)
    else:
        raise SystemExit("Use repair or paired")
