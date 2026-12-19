"""Produce expanding quotation sets for the private-evidence follow-up without labels."""

import csv
import hashlib
import json
import sys
from time import perf_counter as clock

import numpy as np

from src.claim_sheet import Topics
from src.clause_data import CACHE, RESULTS, ROOT, read
from src.sheet_controls import CAPS, expected_sign
from src.show_evidence import add_best
from src.sole import make_terms

METHODS = ("path", "scalar", "independent", "fraction")
WEIGHTS = (0.25, 0.5, 1, 2, 4, 8)
TOL = 1e-6
SETTINGS = dict(nodes=513, steps=6, per_topic=True, screens=1, tol=TOL)
DEST = ROOT / "output" / "sheet" / "sole.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, rows):
    with (RESULTS / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def planned(part):
    if part == "dev":
        return {k: WEIGHTS for k in METHODS}
    if part != "test":
        raise ValueError("Check phase")
    order = json.loads(DEST.read_bytes())
    if order["source"] != digest(RESULTS / "sole_scores_shared_dev.csv"):
        raise ValueError("Development scores changed")
    return {k: sorted(set([order["choice"][k]] + ([1] if k == "path" else []))) for k in METHODS}


def cards(x, menu, r, costs, d, rows):
    p, q = x["p"][r], x["q"][r]
    s = x["mentioned"][d]
    w = expected_sign(x["guess"][d], s, x["positive"][d])
    uniq = {}
    out = {}
    for method, weights in menu.items():
        before = clock()
        u, v, t, z, unique = make_terms(p, q, s, w, method)
        uniq[method] = unique
        book = Topics(u, v, costs) if u is not None else None
        setup = clock() - before
        for value in weights:
            start = clock()
            mask = np.empty((len(CAPS), len(costs)), bool)
            lock = None
            gap = 0.0
            failed = visited = 0
            rate = t + value * z
            for i in reversed(range(len(CAPS))):
                if book is None:
                    mask[i] = add_best(rate, costs, [CAPS[i]], lock)[1][0]
                else:
                    fit = book.optimize(rate, CAPS[i], lock, **SETTINGS)
                    mask[i] = fit.mask
                    gap = max(gap, fit.gap)
                    failed += int(fit.gap > TOL + 1e-10)
                    visited += fit.nodes
                lock = np.where(mask[i], 0, -1).astype("i")
            seconds = clock() - start
            if (mask[:-1] & ~mask[1:]).any() or (mask @ costs > CAPS).any():
                raise ArithmeticError("Infeasible display")
            label = f"{method}_{value:g}"
            rows.append(
                dict(
                    doc=d,
                    method=label,
                    setup_s=setup,
                    solve_s=seconds,
                    total_s=setup + seconds,
                    gap=gap,
                    failed=failed,
                    visited=visited,
                )
            )
            out[label] = mask
    return np.stack(list(uniq.values())), tuple(out), np.stack(list(out.values()))


def run(part, model):
    if model not in ("external", "shared", "lexical") or (part == "dev" and model != "shared"):
        raise ValueError("Check reader")
    menu = planned(part)
    doc = read(part)
    with np.load(CACHE / f"calibrated-{model}-{part}.npz") as weights:
        data = {k: weights[k] for k in ("p", "q", "mentioned", "guess", "positive")}
    masks, est, timing = [], [], []
    for i, r in enumerate(doc.rows):
        prediction, names, items = cards(data, menu, r, doc.words[r], i, timing)
        masks.append(items)
        est.append(prediction)
        print(
            part,
            model,
            i,
            len(names),
            round(sum(x["solve_s"] for x in timing[-len(names) :]), 3),
            flush=True,
        )
    tag = f"sole_{model}_{part}"
    np.savez_compressed(
        CACHE / f"{tag}.npz", unique=np.stack(est), displays=np.concatenate(masks, -1), names=names
    )
    write(f"sole_cost_{model}_{part}", timing)


if __name__ == "__main__":
    run(*sys.argv[1:])
