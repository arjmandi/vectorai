"""Choose on the eight development titles. Larger candidate pool, restricted active rows."""

import json
import time
from dataclasses import asdict
from itertools import product

import numpy as np

from src.origin_law import Recipe, event_model, grid, mixed

from .common import write
from .origin_fit import SAVE, path
from .pivot_choice import quality, truth
from .volume_data import titles

LAWS = ("hazard", "prior", "independent")
NAMES = ("prior", "independent", "later", "pooled", "given", "link")
LIMITS = (1.0, 2.0, 4.0, 0.0)
STRENGTH = (0.5, 1.0, 1.5, 2.0)
ALPHA = (0.25, 0.5, 0.75, 1.0)
DEPTHS = (1, 2, 4, 8, 16, 32)
PLAN = SAVE / "policy.json"
COSTS = SAVE / "pricing.json"
CTRL = ("all_8", "all_32", "all_partial_8", "all_partial_32")


def material(part):
    bank = {}
    for j in titles(part):
        with np.load(path(j)) as v:
            for k in v:
                bank.setdefault(k, []).append(v[k])
    a = {k: np.concatenate(g) for k, g in bank.items()}
    for k in ("prior", "later", "independent", "hazard"):
        a[k] = a[k].astype("d")
    return a


def grade(values, y, spec):
    scores = quality(y, values)
    scores["ordinary"] = 0.5 * (
        scores["all_32"]
        + scores["all_8"]
        + 0.5 * (scores["all_partial_32"] + scores["all_partial_8"])
    )
    return {**asdict(spec), **scores}


def run(x, y):
    prior = x["prior"]
    for k in NAMES[:3]:
        yield grade(x[k], y, Recipe(model=k, depth=0))
    for law in LAWS:
        a = event_model(x, law)
        for k in NAMES[3:]:
            start = time.perf_counter()
            for beta, limit in product(STRENGTH, LIMITS) if k != "pooled" else [(1.0, 0.0)]:
                for depth, p in grid(x, a, k, beta, limit, DEPTHS if k != "pooled" else (0,)):
                    for alpha in ALPHA:
                        spec = Recipe(law, k, depth, beta, limit, alpha)
                        result = mixed(p, prior, alpha)
                        yield grade(result, y, spec)
            print(law, k, round(time.perf_counter() - start, 3), flush=True)


def rank(row, key="objective"):
    return (
        -row[key],
        row["depth"],
        NAMES.index(row["model"]),
        row["limit"] or np.inf,
        row["beta"],
        row["alpha"],
        LAWS.index(row["law"]),
    )


def select():
    x = material("val")
    y = truth("val")
    rows = list(run(x, y))
    b = rows[0]
    for v in rows:
        v["safe"] = bool(all(v[k] + 0.01 >= b[k] for k in CTRL))
    write("origin_choice", rows)
    chosen = min(rows, key=rank)
    print("choice", chosen, flush=True)
    family = {"by_" + k: min((v for v in rows if v["model"] == k), key=rank) for k in NAMES}
    for l1 in LAWS:
        family["start_" + l1] = min(
            [x for x in rows if x["law"] == l1 and x["model"] in ("given", "link")], key=rank
        )
    for count in DEPTHS:
        family[f"length_{count}"] = min([x for x in rows if x["depth"] == count], key=rank)
    family["protected"] = min([v for v in rows if v["safe"]], key=rank)
    family["ordinary"] = min(rows, key=lambda v: rank(v, "ordinary"))
    family["wide"] = min([v for v in rows if v["depth"] == 32 and v["model"] == "link"], key=rank)
    family["bounded"] = min(
        [v for v in rows if v["depth"] == 32 and v["model"] == "link" and v["limit"] > 0], key=rank
    )
    PLAN.write_text(json.dumps(dict(choice=chosen, controls=family), indent=2) + "\n")
    for name in ("protected", "ordinary", "wide", "bounded"):
        print(name, family[name], flush=True)


if __name__ == "__main__":
    select()
