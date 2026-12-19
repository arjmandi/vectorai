"""Reconstruct complete paths for each queue after commitments, before any scoring."""

import csv
import gc
import sys
from hashlib import sha256

import numpy as np

from src.beacon import require
from src.beacon_record import digest
from src.conduit_policy import CURRENT, FREE, OLD, RETURN, ROUTES
from src.squadshifts import PANELS
from src.squadshifts_observe import folder
from src.squadshifts_rules import METHODS, RETURNED, restore
from src.velocity_store import check_seals

from .common import write
from .conduit_data import models as forecast
from .conduit_validate import audit
from .dividend_estimate import models
from .overtake_select import law
from .pledge_service import forecasts
from .reader_replay import records
from .squadshifts_menu import control, validate
from .squadshifts_service import inputs, logs, outside


def read(panel, stem):
    if panel == "design":
        with (folder(panel) / (stem + ".csv")).open() as f:
            return list(csv.DictReader(f))
    return [r for r in records("squadshifts_" + stem) if r["panel"] == panel]


def decisions(panel, state, view):
    f = folder(panel) / "decision.npz"
    (summary,) = read(panel, "service")
    (fixed,) = read(panel, "menu")
    require(
        summary["sha"] == digest(f)
        and int(summary["size"]) == f.stat().st_size
        and int(summary["n"]) == len(state.words.addresses)
        and int(summary["methods"]) == len(METHODS),
        "Decision changed",
    )
    with np.load(f) as a:
        data = dict(a)
    codes = data.pop("fixed")
    validate(codes)
    require(fixed["sha"] == sha256(codes.tobytes()).hexdigest(), "Wrong fixed archive")
    items = restore(state.y, data)
    require(np.array_equal(items[FREE].code, codes[:, -1]), "Different exchange proposal")
    for k, item in items.items():
        pointer = view.lead if RETURNED[k] == "main_locator" else view.j
        use = item.act.mask == 0
        require(
            np.array_equal(item.code[use], 2 * pointer[use]) and np.all(item.code[~use] % 2 == 1),
            "Wrong zero-depth words",
        )
    return data, codes, items


def check(panel, prepared):
    state, view, raw = inputs(panel)
    data, codes, items = decisions(panel, state, view)
    prior, trees, fresh, prices = prepared
    base = control(state.y, state.words, view.maps, prior, trees)
    parts = [METHODS.index(k) for k in CURRENT]
    committed = {k: (z[parts] if k in ("code", "mask", "trace") else z) for k, z in data.items()}
    diaries = read(panel, "queues")
    events = audit(panel, base, view, view.proposal, fresh, raw, committed, diaries)
    independent, fees = outside(base, view, raw, prices)
    for k, a in independent.items():
        b = items[k]
        require(
            np.array_equal(a.act.trace, b.act.trace) and np.array_equal(a.code, b.code),
            "Independent service changed",
        )
    fees.update({r["method"]: int(r["required"]) for r in diaries})
    fees[OLD] = fees[RETURN] - int(np.sum(items[RETURN].act.mask == 0))
    repeated = [{k: str(v) for k, v in row.items()} for row in logs(panel, items, fees)]
    require(repeated == read(panel, "actions") and fees[OLD] == len(raw), "Changed prices")
    target = folder(panel) / "events.npz"
    with target.open("wb" if panel == "design" else "xb") as file:
        np.savez_compressed(file, **events)
    print(panel, len(raw), len(items), len(ROUTES), codes.shape[1], flush=True)
    return dict(
        panel=panel,
        n=len(raw),
        methods=len(items),
        routes=len(ROUTES),
        steps=8 * len(raw),
        fixed=codes.shape[1],
        events_sha=digest(target),
        bytes=target.stat().st_size,
    )


def main(pilot=False):
    if not pilot:
        check_seals(
            "SQUADSHIFTS-PLAN",
            "SQUADSHIFTS-OPEN",
            "SQUADSHIFTS-SERVICE",
            "SQUADSHIFTS-SERVICE-CODE",
            "SQUADSHIFTS-PARITY",
        )
    prepared = law(), models(), forecast(), forecasts()
    result = []
    for panel in ("design",) if pilot else PANELS:
        result.append(check(panel, prepared))
        gc.collect()
    if not pilot:
        write("squadshifts_audit", result)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["pilot"]), "Usage: [pilot]")
    main(len(sys.argv) == 2)
