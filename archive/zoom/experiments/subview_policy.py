"""Choose on the previous selectors and seal each other schedule before grading."""

import hashlib
import itertools
import json
import sys
import time

import numpy as np

from src.data import RESULTS
from src.revision import combine, price

from .common import write
from .edit_build import available, labeled
from .edit_scores import predictions
from .edit_select import SETTINGS as OLD
from .edit_select import WEIGHTS, Proposal
from .ladder_views import LEVELS
from .subview_read import LEAD, RULES, SEEDS, SETTINGS, output, pool

BASE = ("direct", "projection")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def options():
    donors = [(None, 0.0)] + [(k, v) for k in BASE for v in (0.25, 0.5, 0.75)]
    for name in RULES:
        for i, (add, mix) in enumerate(donors):
            for j, weight in enumerate(WEIGHTS):
                yield dict(
                    name=name, weights=weight, add=add, mix=mix, free=False, index=f"{name}.{i}.{j}"
                )


def scores(row, values, earlier):
    t = time.perf_counter()
    prev = Proposal.from_scores(row, values)
    bank = {k: prev.estimate(earlier[k]) for k in BASE}
    old = time.perf_counter() - t
    with np.load(output(row.part, row.i)) as f:
        if f["identifier"].item() != row.identifier:
            raise ValueError("Predictions in different order")
        for r in RULES:
            for name in (r, *(r + "." + str(s) for s in SEEDS)):
                bank[name] = [f[f"{name}_{j}"] for j in range(3)]
    return bank, old


def choose(paths, bank, spec):
    score = bank[spec["name"]]
    if spec.get("add"):
        score = combine(score, bank[spec["add"]], spec["mix"])
    return price(paths, score, spec["weights"], spec["free"])


def select():
    catalog = list(options())
    fixed = json.loads(OLD.read_bytes())
    totals = np.zeros((len(catalog), 3))
    n = 0
    for p in pool("dev"):
        for (row, y), (ident, raw) in zip(labeled([p]), predictions(p), strict=True):
            if ident != row.identifier:
                raise ValueError("Invalid group order")
            bank, _ = scores(row, raw, fixed)
            for i, spec in enumerate(catalog):
                z = choose(row.paths, bank, spec)
                totals[i] += [v[k] for v, k in zip(y, z, strict=True)]
            n += 1
        print(p, n, flush=True)
    if n != 384:
        raise ArithmeticError("Unexpected selector size")
    record = []
    for spec, total in zip(catalog, totals / n, strict=True):
        record.append(
            dict(
                index=spec["index"],
                source=spec["name"],
                add=spec["add"] or "",
                mix=spec["mix"],
                weights=WEIGHTS.index(spec["weights"]),
                macro=float(total.mean()),
                **dict(zip(LEVELS, total, strict=True)),
            )
        )
    write("subview_selection", record)

    def best(interval):
        i = max(
            (i for i, r in enumerate(catalog) if (r["name"] == LEAD) == interval),
            key=lambda i: record[i]["macro"],
        )
        print(record[i], flush=True)
        return catalog[i]

    methods = {"subview": best(True), "control": best(False)}
    for k in BASE:
        methods[k] = dict(name=k, weights=fixed[k]["weights"], free=False)
    for k in list(methods):
        methods[k + "_free"] = dict(methods[k], free=True)
    for r in RULES:
        for s in (r, *(r + "." + str(seed) for seed in SEEDS)):
            methods[s] = dict(name=s, weights=WEIGHTS[0], free=False)
    body = json.dumps(dict(methods=methods, earlier=digest(OLD)), indent=2) + "\n"
    if SETTINGS.exists() and SETTINGS.read_text() != body:
        raise ArithmeticError("A different selector is already frozen")
    SETTINGS.write_text(body)


def file(group):
    return RESULTS / f"subview_decisions_{group}.npz"


def serve(group):
    if group not in ("remaining", "older"):
        raise ValueError("Check evaluation panel")
    settings = json.loads(SETTINGS.read_text())
    methods = settings["methods"]
    if settings["earlier"] != digest(OLD):
        raise ArithmeticError("Older selectors changed")
    old = json.loads(OLD.read_text())
    cost = []
    paths = []
    for p in pool(group):
        for row, (ident, values) in zip(available([p]), predictions(p), strict=True):
            if ident != row.identifier:
                raise ValueError("Check document order")
            bank, bill = scores(row, values, old)
            t = time.perf_counter()
            plan = [choose(row.paths, bank, s) for s in methods.values()]
            stop = time.perf_counter() - t
            for spec, (a, b, c) in zip(methods.values(), plan, strict=True):
                if not spec["free"] and not (row.paths.left[a, b] and row.paths.right[b, c]):
                    raise ArithmeticError("Non-nested display")
            paths.append(plan)
            cost.append(dict(part=p, index=row.i, id=ident, earlier=bill, choose=stop))
        print(group, p, len(paths), flush=True)
    if len(paths) != {"remaining": 919, "older": 1220}[group]:
        raise ArithmeticError("Unexpected panel size")
    write("subview_planning_" + group, cost)
    result = dict(
        selection=digest(SETTINGS),
        method=list(methods),
        names=[r["id"] for r in cost],
        part=[r["part"] for r in cost],
        index=[r["index"] for r in cost],
        paths=np.array(paths, "i"),
    )
    if file(group).exists():
        with np.load(file(group)) as f:
            if any(not np.array_equal(f[k], v) for k, v in result.items()):
                raise ArithmeticError("Schedules differ")
    else:
        np.savez_compressed(file(group), **result)
    print("locked", group, digest(file(group)), flush=True)


def schedules(group):
    with np.load(file(group)) as f:
        if f["selection"].item() != digest(SETTINGS):
            raise ArithmeticError("Check selection")
        methods = f["method"].tolist()
        items = []
        for p, i, ident, x in zip(f["part"], f["index"], f["names"], f["paths"], strict=True):
            items.append((str(p), int(i), str(ident), dict(zip(methods, x.tolist(), strict=True))))
        return {k: list(rows) for k, rows in itertools.groupby(items, key=lambda z: z[0])}


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        select()
    else:
        serve(sys.argv[1])
