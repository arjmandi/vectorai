"""Price paid replies in parallel with no access to the rest of each queue's replies."""

import sys
from hashlib import sha256
from time import perf_counter as clock
from types import SimpleNamespace

import numpy as np

from src.beacon import require
from src.beacon_record import digest
from src.capacity import (
    CONTROL,
    NAMES,
    PRIMARY,
    ROUTES,
    STUDIES,
    TRIALS,
    Batches,
    Meter,
    fixed,
    proposals,
    run,
)
from src.data import CACHE
from src.overtake import PREMIUMS
from src.overtake_trial import changes
from src.trail import Access
from src.velocity_store import check_seals
from src.verdict_policy import PANELS

from .common import write
from .dividend_estimate import models, setup
from .dividend_service import signal
from .nearby_stream import questions
from .overtake_select import law
from .pledge_service import context

HOME = CACHE / "capacity"
PRIOR = SimpleNamespace(u=2, v=8)


def alternatives(run):
    return {k: name for name, (r, k) in TRIALS.items() if r == run}


def serve(panel, base, view, raw):
    t = clock()
    quote = view.quotes.access("equilibrium")
    j, first = proposals(base, quote)
    start = clock()
    readings, log, calls, rounds = {}, {}, [], []
    for key, (route, budget, size) in STUDIES.items():
        gate = Meter(raw)
        a = clock()
        batches = Batches.make(base.n, budget, size)
        tags = alternatives(key)
        responses = run(base, gate, j, first[ROUTES[route][0]], route, batches, tuple(tags))
        elapsed = clock() - a
        rounds.extend(
            dict(panel=panel, run=key, round=k + 1, count=v) for k, v in enumerate(gate.rounds)
        )
        calls.append(
            dict(
                panel=panel,
                run=key,
                n=base.n,
                size=size or base.n,
                queues=len(batches.limits),
                budget=budget,
                issued=sum(gate.rounds),
                rounds=len(gate.rounds),
                largest=max(gate.rounds),
                first=gate.rounds[0],
                below32=sum(v for v in gate.rounds if v < 32),
                seconds=elapsed,
            )
        )
        for tag, answer in responses.items():
            name = tags[tag]
            gate.confirm(answer.act)
            quote.audit(j, answer.act.mask, answer.code)
            readings[name] = answer
            active = tag == "protected"
            log[name] = dict(
                **signal(panel, name, answer, quote, elapsed if active else 0.0),
                **changes(base, PRIOR, answer),
                issued_by=key,
            )
    stop = clock()
    outputs = {}
    receipts = []
    for u, v in PREMIUMS:
        endpoint = Access(raw)
        for tag, code in fixed(base, u, v, endpoint):
            require(CONTROL[tag][-1] == endpoint.round, "Fixed depth changed")
            outputs[tag] = code
        require(np.all(endpoint.mask == 255), "Missing control observation")
        receipts.append(
            dict(
                panel=panel,
                u=u,
                v=v,
                n=base.n,
                rounds=endpoint.round,
                total=int(endpoint.receipts.sum()),
                sha=sha256(
                    np.stack([z for k, z in outputs.items() if CONTROL[k][:2] == (u, v)]).tobytes()
                ).hexdigest(),
            )
        )
    require(set(readings) == set(NAMES) and set(outputs) == set(CONTROL), "Missing policies")
    timings = dict(opening=start - t, adaptive=stop - start, static=clock() - stop)
    arrays = dict(
        mask=np.stack([readings[k].act.mask for k in NAMES]),
        trace=np.stack([readings[k].act.trace for k in NAMES]),
        code=np.stack([readings[k].code for k in NAMES]),
        fixed=np.stack([outputs[k] for k in CONTROL]),
        pointer=j,
    )
    return arrays, timings, [log[k] for k in NAMES], calls, rounds, receipts


def path(panel, suffix="decisions"):
    require(panel in PANELS, "Wrong panel")
    return HOME / (panel + "-" + suffix + ".npz")


def main(pilot=False):
    check_seals(
        "CAPACITY-PLAN",
        "ACCORD-PLAN",
        "ACCORD-SERVICE-CODE",
        "PLEDGE-SERVICE-CODE",
        "DIVIDEND-SELECT",
        "DIVIDEND-FIT",
        "FEATHER-QUOTE",
        "RESCUE-SERVICE",
        "OVERTAKE-SELECT",
    )
    if not pilot:
        check_seals("CAPACITY-CODE")
        HOME.mkdir(exist_ok=True)
        require(not any(path(panel).exists() for panel in PANELS), "Previous receipt")
    estimates, prior = models(), law()
    queries = {} if pilot else questions()
    services, receipts, actions, rounds, synchronization = [], [], [], [], []
    for panel, n in ({"check": 3072} if pilot else PANELS).items():
        t = clock()
        y, raw, ids, words, view = context(panel, queries)
        base = setup(panel, words, y, prior, estimates)
        prepared = clock()
        saved, timing, local, batch, steps, fixed_log = serve(panel, base, view, raw)
        served = clock()
        require(local[0]["method"] == PRIMARY and local[0]["reads"] == n, "Wrong primary budget")
        print(panel, n, local[0]["paid"], batch[0]["rounds"], round(served - t, 3), flush=True)
        if pilot:
            from .capacity_validate import audit

            audit(base, view, raw, saved, local, panel)
            print("pilot verified")
            return
        file = path(panel)
        with file.open("xb") as f:
            np.savez_compressed(f, **saved)
        services.append(
            dict(
                panel=panel,
                n=n,
                methods=len(local),
                controls=len(CONTROL),
                **ids,
                action_sha=digest(file),
                size=file.stat().st_size,
                setup=prepared - t,
                **timing,
                total=clock() - t,
            )
        )
        actions.extend(local)
        rounds.extend(steps)
        synchronization.extend(batch)
        receipts.extend(fixed_log)
        del base, raw, saved, view, words
    for name, rows in (
        ("service", services),
        ("actions", actions),
        ("rounds", rounds),
        ("batches", synchronization),
        ("fixed", receipts),
    ):
        write("capacity_" + name, rows)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["pilot"]), "Usage: [pilot]")
    main(len(sys.argv) == 2)
