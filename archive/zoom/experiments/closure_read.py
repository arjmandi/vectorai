"""Produce nested legal paths with optional waiting for the same offered objects."""

import hashlib
import sys
import time
from pathlib import Path

import numpy as np

from src.data import RESULTS
from src.route_close import Boundary
from src.route_watch import bounds, edges

from .common import write
from .edit_build import get
from .ladder_views import LEVELS, sheets
from .route_controls import units
from .route_grade import verified
from .route_read import LIMIT, METHODS, RULES, cache

MODES = ("protected", "uncut")
REPAIR = ("paths", "direct", "word")
POLICIES = (*RULES, *["repair_" + s for s in REPAIR], "prefix")


def file(group):
    return RESULTS / f"closure_screens_{group}.npz"


def check(keys):
    for name in keys:
        for line in Path("SUBVIEW_CLOSURE" + name + ".sha256").read_text().splitlines():
            sha, path = line.split(None, 1)
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha:
                raise ArithmeticError("Unexpected change to " + path)


def apply(rule, grid, raw):
    t = time.perf_counter()
    a = rule.enlarge(grid)
    u = time.perf_counter()
    b = rule.general(grid)
    v = time.perf_counter()
    schedules = a.screens.copy()
    # Use the general optimizer for the one unconstrained model and whenever a
    # last-bit perturbation actually changes a maximum for any other forecast.
    better = b.value > a.value + 1e-10
    override = better.copy()
    override[RULES.index("direct")] = True
    schedules[override] = b.screens[override]
    if np.any(b.value < a.value - 1.0e-9):
        raise ArithmeticError("General search missed a restricted path")
    direct = RULES.index("direct")
    remain = np.arange(len(grid)) != direct
    if np.any(b.value[remain] - a.value[remain] > 1e-5):
        raise ArithmeticError("Unexpected violation of search theorem")
    indices = [METHODS.index(m) for m in (*REPAIR, "start")]
    repaired = rule.close(bounds(raw[indices]))
    result = np.concatenate((schedules, repaired))
    rule.verify(result)
    return result, dict(
        fast=u - t,
        general=v - u,
        repair=time.perf_counter() - v,
        direct_extra=b.value[direct] - a.value[direct],
        extra=float(np.max(np.abs(b.value[remain] - a.value[remain]))),
        corrections=better[remain].sum(),
    )


def run(group, smoke=False):
    if not smoke:
        check(["", "_PLAN"])
    rows, ids, plans, widths = verified(group)
    begin = time.perf_counter()
    sealed = np.full((len(ids), 3, len(MODES), len(POLICIES), LIMIT, 2), -1, dtype=np.int8)
    n = 0
    stats = []
    for p, spec in rows.items():
        with np.load(cache(p)) as f:
            for doc, (_, i, ident, earlier) in zip(sheets(p), spec, strict=True):
                if not (ident == doc.identifier == ids[n] and i == doc.i and doc.target is None):
                    raise ArithmeticError("Check input order")
                views = get(p, i, True).unpack(earlier["direct"])
                for j, (view, k) in enumerate(zip(views, widths[n], strict=True)):
                    if k < 2:
                        continue
                    grid = f[f"{i}_{j}"]
                    sides = edges(view, units(view), doc.group.scope)
                    for h, mode in enumerate(MODES):
                        rule = Boundary(*sides[2 * h : 2 * h + 2])
                        schedule, cost = apply(rule, grid, plans[n, j, :, :k])
                        sealed[n, j, h, :, :k] = schedule
                        stats.append(
                            dict(
                                id=ident,
                                part=p,
                                index=i,
                                level=LEVELS[j],
                                blocks=k,
                                mode=mode,
                                **cost,
                            )
                        )
                n += 1
                if i % 120 == 0:
                    print(
                        group,
                        p,
                        i,
                        n,
                        len(stats),
                        round(time.perf_counter() - begin, 3),
                        flush=True,
                    )
                if smoke and n == 10:
                    print(stats[-1])
                    return
    record = dict(method=POLICIES, modes=MODES, ids=ids, plan=sealed, counts=widths)
    if file(group).exists():
        with np.load(file(group)) as f:
            if any(not np.array_equal(f[k], v) for k, v in record.items()):
                raise ArithmeticError("Decisions changed")
    else:
        np.savez_compressed(file(group), **record)
    write("closure_timing_" + group, stats)
    print("sealed", n, len(stats), round(time.perf_counter() - begin, 3), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], "smoke" in sys.argv)
