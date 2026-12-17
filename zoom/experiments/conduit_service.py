"""Queue access under the fixed release rule, without labels or counterfactual paths."""

import sys
from hashlib import sha256
from time import perf_counter as clock

import numpy as np

from src.beacon import require
from src.beacon_record import digest
from src.capacity import Batches, Meter, run
from src.conduit_model import HOME
from src.conduit_policy import (
    CURRENT,
    FREE,
    MAIN,
    PLANS,
    ROUTES,
    TRIALS,
    VIEWS,
    bids,
    charges,
    collect,
    ranker,
    returned,
    votes,
)
from src.dividend import LABELS
from src.overtake_trial import changes
from src.velocity_store import check_seals
from src.verdict_policy import PANELS

from .capacity_service import PRIOR
from .common import write
from .conduit_data import models, observations
from .dividend_estimate import models as previous
from .dividend_estimate import setup
from .dividend_service import signal
from .nearby_stream import questions
from .overtake_select import law
from .pledge_service import context


def path(panel, suffix="decisions"):
    require(panel in PANELS, "Wrong panel")
    return HOME / (panel + "-" + suffix + ".npz")


def record(panel, base, j, endpoints, name, answer, seconds):
    k = "fixed" if name == FREE else TRIALS[name][0]
    q = endpoints[ranker(name)]
    q.audit(j, answer.act.mask, answer.code)
    stops = answer.act.mask == 0
    returned_quote = endpoints[returned(name)]
    returned_quote.audit(j, answer.act.mask, answer.code)
    return dict(
        **signal(panel, name, answer, q, seconds),
        **changes(base, PRIOR, answer),
        issued_by=k,
        ranker=ranker(name),
        quote=returned(name),
        accepted_sha=sha256(returned_quote.packet[stops].tobytes()).hexdigest(),
        required=charges(name, base.n, int(stops.sum())),
    )


def serve(panel, base, view, obs, fits, raw):
    t = clock()
    j, first, quotes, estimates = bids(base, view, obs, fits)
    timing = clock() - t
    issued, rounds, stats, durations = {}, [], [], {}
    for key, (route, budget) in PLANS.items():
        gate = Meter(raw)
        start = clock()
        batches = Batches.make(base.n, budget)
        result = run(base, gate, j, first[route], "primary", batches, votes(key))
        elapsed = clock() - start
        for item in result.values():
            gate.confirm(item.act)
        issued[key] = result
        durations[key] = elapsed
        rounds.extend(
            dict(panel=panel, run=key, round=k + 1, count=v) for k, v in enumerate(gate.rounds)
        )
        stats.append(
            dict(
                panel=panel,
                run=key,
                n=base.n,
                budget=budget,
                issued=sum(gate.rounds),
                rounds=len(gate.rounds),
                largest=max(gate.rounds),
                first=gate.rounds[0],
                below32=sum(v for v in gate.rounds if v < 32),
                seconds=elapsed,
            )
        )
    answers = collect(base.y, j, issued)
    logs = []
    for name, item in answers.items():
        elapsed = 0.0 if name == FREE else durations.pop(TRIALS[name][0], 0.0)
        logs.append(record(panel, base, j, quotes, name, item, elapsed))
    require(tuple(answers) == CURRENT and not durations, "Missing receipts")
    data = dict(
        mask=np.stack([a.act.mask for a in answers.values()]),
        trace=np.stack([a.act.trace for a in answers.values()]),
        code=np.stack([a.code for a in answers.values()]),
        pointer=j,
        price=np.stack([first[k] for k in ROUTES]),
        forecasts=np.array([[estimates[k][z] for z in LABELS] for k in VIEWS]),
    )
    return data, logs, stats, rounds, timing


def main(pilot=False):
    check_seals(
        "CONDUIT-READ",
        "CONDUIT-PLAN",
        "CONDUIT-FIT",
        "CAPACITY-CODE",
        "CAPACITY-SERVICE",
        "CAPACITY-AUDIT",
        "DIVIDEND-SELECT",
        "RESCUE-SERVICE",
        "OVERTAKE-SELECT",
    )
    if not pilot:
        check_seals("CONDUIT-CODE")
        require(not any(path(p).exists() for p in PANELS), "Existing decisions")
    estimates, prior, fits = previous(), law(), models()
    queries = {} if pilot else questions()
    services, actions, batches, rounds = [], [], [], []
    for panel, n in ({"check": 3072} if pilot else PANELS).items():
        t = clock()
        y, raw, ids, words, view = context(panel, queries)
        base = setup(panel, words, y, prior, estimates)
        obs = observations(panel, y)
        prepared = clock()
        data, logs, stats, steps, opening = serve(panel, base, view, obs, fits, raw)
        served = clock()
        require(logs[0]["method"] == MAIN and logs[0]["reads"] == n, "Different budget")
        print(panel, n, logs[0]["paid"], stats[0]["rounds"], round(served - t, 3), flush=True)
        if pilot:
            from .conduit_validate import audit

            audit(panel, base, view, obs, fits, raw, data, logs)
            print("verified design set")
            return
        f = path(panel)
        with f.open("xb") as file:
            np.savez_compressed(file, **data)
        services.append(
            dict(
                panel=panel,
                n=n,
                methods=len(logs),
                **ids,
                action_sha=digest(f),
                size=f.stat().st_size,
                setup=prepared - t,
                openings=opening,
                serving=served - prepared,
                total=clock() - t,
            )
        )
        actions.extend(logs)
        rounds.extend(steps)
        batches.extend(stats)
        del base, raw, words, data, view, obs
    for name, rows in (
        ("service", services),
        ("actions", actions),
        ("batches", batches),
        ("rounds", rounds),
    ):
        write("conduit_" + name, rows)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["pilot"]), "Usage: [pilot]")
    main(len(sys.argv) == 2)
