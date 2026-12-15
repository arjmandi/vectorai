"""Choose every intermediate display before scoring it. All non-oracle decisions are saved."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src.data import RESULTS
from src.overview import BUDGETS
from src.route import greedy, independent, solve, validate
from src.subview_check import estimates
from src.subview_offer import WIDTH, proposals

from .common import write
from .edit_build import features, get
from .ladder_views import LEVELS
from .route_controls import SETTINGS, control, dictionary, units
from .route_fit import restore
from .scidata import load
from .subview_build import AREA
from .subview_fit import SEEDS, batch
from .subview_policy import digest, schedules
from .subview_read import output, pool

FIELDS = ("paths", "whole", "singleton", "endpoint", "uniform", "direct")
RULES = (*FIELDS, "word", "lexical")
METHODS = (*RULES, "risk", "greedy", "independent", "start")
LIMIT = max(BUDGETS) // WIDTH


def verify(group, done=False):
    if group not in ("older", "remaining"):
        raise ValueError("Check evaluation set")
    files = (
        "ROUTE",
        "ROUTE_FIT",
        "ROUTE_CONTROLS",
        "ROUTE_CHOICE",
        "ROUTE_SEARCH",
        "ROUTE_TRAINED",
        "ROUTE_APPLY",
        "FROZEN",
        group,
    )
    for key in (*files, *(("ROUTE_GRADE", "ROUTE_" + group) if done else ())):
        for line in Path(f"SUBVIEW_{key}.sha256").read_text().splitlines():
            checksum, path = line.split(None, 1)
            if digest(Path(path)) != checksum:
                raise ArithmeticError("Inconsistent source " + path)
    rows = schedules(group)
    if (
        list(rows) != pool(group)
        or sum(map(len, rows.values())) != {"remaining": 919, "older": 1220}[group]
    ):
        raise ValueError("Missing or repeated articles")
    return rows


def path(group):
    return RESULTS / f"route_decisions_{group}.npz"


def cache(p):
    return AREA / f"routes-{p}.npz"


def paths(grid):
    choice = solve(grid).starts
    other = np.stack(
        [
            solve(grid[0], True).starts,
            greedy(grid[0]),
            independent(grid[0]),
            np.zeros_like(choice[0]),
        ]
    )
    plan = np.vstack((choice, other))
    validate(plan[:-2])
    return plan


def old(f, j, q, size, k):
    def generate(m):
        h = f[f"{m}.h_{j}"][q : q + 1, :k].astype(float)
        d = f[f"{m}.d_{j}"][q : q + 1, :k, :k].astype(float)
        r = dict(estimates(h, d, size[None, :k]))
        if abs(r["balanced"][0, 0, -1] - f[f"{m}.balanced_{j}"][q]) > 2e-6:
            raise ArithmeticError("Prior credit drift")
        return {key: v[0] for key, v in r.items()}

    result = generate("paths")
    result["paths"] = result.pop("balanced")
    result["whole"] = generate("whole")["balanced"]
    return result


@torch.inference_mode()
def one(doc, obs, info, choices, direct, readers):
    if doc.target is not None:
        raise ArithmeticError("Unexpected target")
    start = time.perf_counter()
    row = get(doc.part, doc.i, True)
    selected = row.unpack(direct)
    counts = [len(units(v)) for v in selected]
    items = []
    for j, q in enumerate(direct):
        raw = proposals(doc, obs, row, j).arrays()
        items.append({key: v[q : q + 1] for key, v in raw.items()})
        if int(raw["count"][q]) != counts[j]:
            raise ArithmeticError("Block count changed")
    x = batch(items, False)
    t = time.perf_counter()
    curve = np.mean([m(x)["curve"].numpy().astype(float) for m in readers], axis=0)
    u = time.perf_counter()
    costs = dict(inputs=t - start, direct=u - t, prior=0.0, controls=0.0, solve=0.0)
    plan = np.full((3, len(METHODS), LIMIT), -1, dtype=np.int16)
    predictions = {}
    with np.load(output(doc.part, doc.i)) as f:
        if f["identifier"].item() != doc.identifier:
            raise ArithmeticError("Inconsistent prediction identity")
        for j, (view, q, k) in enumerate(zip(selected, direct, counts, strict=True)):
            if k < 2:
                predictions[str(j)] = np.zeros((len(RULES), 0, 0))
                continue
            t = time.perf_counter()
            est = old(f, j, q, items[j]["size"][0], k)
            est["direct"] = curve[j, :k, :k]
            costs["prior"] += time.perf_counter() - t
            t = time.perf_counter()
            est.update(control(doc, obs, info, j, view, choices[LEVELS[j]]))
            grid = np.stack([est[m] for m in RULES])
            costs["controls"] += time.perf_counter() - t
            t = time.perf_counter()
            plan[j, :, :k] = paths(grid)
            costs["solve"] += time.perf_counter() - t
            predictions[str(j)] = grid
    return counts, plan, predictions, costs


def run(group, smoke=False):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if smoke:
        rows = schedules(group)
    else:
        rows = verify(group)
    settings = json.loads(SETTINGS.read_text())
    start = time.perf_counter()
    readers = [restore(k) for k in SEEDS]
    setup = time.perf_counter() - start
    history = []
    ids = []
    plans = []
    lengths = []
    hashes = []
    for p, spec in rows.items():
        book = {}
        for (doc, obs), record, (_, i, ident, earlier) in zip(
            features(p), load(p), spec, strict=True
        ):
            if (
                ident != record["id"]
                or ident != doc.identifier
                or i != doc.i
                or "targets" in record
            ):
                raise ArithmeticError("Incorrect paper")
            info = dictionary(record)
            ids.append(ident)
            widths, plan, grid, cost = one(doc, obs, info, settings, earlier["direct"], readers)
            for key, v in grid.items():
                book[str(i) + "_" + key] = v
            lengths.append(widths)
            plans.append(plan)
            history.append(
                dict(id=ident, part=p, index=i, setup=setup if len(ids) == 1 else 0.0, **cost)
            )
            if i % 120 == 0:
                print(group, p, i, len(ids), round(time.perf_counter() - start, 2), flush=True)
            if smoke and len(ids) == 4:
                print(lengths)
                return
        target = cache(p)
        temp = target.with_suffix(".writing.npz")
        np.savez_compressed(temp, **book)
        temp.replace(target)
        hashes.append(hashlib.sha256(target.read_bytes()).hexdigest())
    record = dict(
        ids=ids,
        panels=list(rows),
        sha256=hashes,
        plan=np.stack(plans),
        counts=np.array(lengths),
        method=METHODS,
        columns=RULES,
    )
    if path(group).exists():
        with np.load(path(group)) as f:
            if any(not np.array_equal(f[k], v) for k, v in record.items()):
                raise ArithmeticError("The chosen paths changed")
    else:
        np.savez_compressed(path(group), **record)
    write("route_read_" + group, history)
    print(
        "sealed",
        group,
        len(ids),
        digest(path(group)),
        round(time.perf_counter() - start, 2),
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1], "smoke" in sys.argv)
