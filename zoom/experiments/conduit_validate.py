"""Verify the sorted paths, including both crossed decisions, after collecting all receipts."""

import numpy as np

from src.beacon import require
from src.beacon_record import digest
from src.capacity import NAMES as PREVIOUS
from src.capacity import VOTES, Batches
from src.capacity_audit import Audit
from src.conduit_policy import (
    CURRENT,
    OLD,
    PLANS,
    RETURN,
    ROUTES,
    VIEWS,
    bids,
    collect,
    votes,
)
from src.dividend import LABELS
from src.velocity_store import check_seals
from src.verdict_policy import PANELS

from .capacity_service import path as earlier
from .common import write
from .conduit_data import models, observations
from .conduit_service import path, record
from .dividend_estimate import models as previous
from .dividend_estimate import setup
from .nearby_stream import questions
from .overtake_select import law
from .pledge_service import context
from .reader_replay import records


def old_paths(panel, data, events):
    for group, tag, suffix in (("service", "action_sha", "decisions"), ("audit", "sha", "events")):
        row = next(t for t in records("capacity_" + group) if t["panel"] == panel)
        f = earlier(panel, suffix)
        require(digest(f) == row[tag], "Earlier response changed")
        with np.load(f) as a:
            if group == "service":
                require(np.array_equal(a["pointer"], data["pointer"]), "Different opening")
                for k in ("mask", "trace", "code"):
                    require(
                        np.array_equal(a[k][PREVIOUS.index(OLD)], data[k][CURRENT.index(RETURN)]),
                        "Different substitution path",
                    )
            else:
                require(
                    np.array_equal(a["order"][0], events["order"][ROUTES.index("earlier")])
                    and np.array_equal(a["code"], events["code"])
                    and np.array_equal(a["path"], events["path"]),
                    "Paid reader changed",
                )


def audit(panel, base, view, obs, fits, raw, data, logs):
    j, first, quotes, estimates = bids(base, view, obs, fits)
    require(
        np.array_equal(j, data["pointer"])
        and np.array_equal(data["price"], np.stack([first[k] for k in ROUTES]))
        and np.array_equal(
            data["forecasts"], np.array([[estimates[k][z] for z in LABELS] for k in VIEWS])
        ),
        "Changed opening price",
    )
    checker = Audit(base, raw)
    orders, results = {}, {}
    for key, (route, budget) in PLANS.items():
        rank, items = checker.get(first[route], "primary", Batches.make(base.n, budget), votes(key))
        require(np.array_equal(orders.setdefault(route, rank), rank), "Budget changed prices")
        results[key] = items
    answers = collect(base.y, j, results)
    require(tuple(t["method"] for t in logs) == tuple(answers) == CURRENT, "Missing answer")
    for k, row in enumerate(logs):
        name = row["method"]
        a = answers[name]
        r = record(panel, base, j, quotes, name, a, float(row["seconds"]))
        require(
            {z: str(v) for z, v in r.items()} == {z: str(v) for z, v in row.items()}
            and np.array_equal(a.act.mask, data["mask"][k])
            and np.array_equal(a.act.trace, data["trace"][k])
            and np.array_equal(a.code, data["code"][k]),
            "Sorted paths disagree",
        )
    events = dict(
        order=np.stack([orders[k] for k in ROUTES]).astype(np.int32),
        code=np.stack([checker.code[k] for k in VOTES]),
        path=checker.path.order.astype(np.uint8),
    )
    if panel in PANELS:
        old_paths(panel, data, events)
    return events


def main():
    check_seals("CONDUIT-CODE", "CONDUIT-SERVICE", "CAPACITY-SERVICE", "CAPACITY-AUDIT")
    estimates, prior, fits, queries = previous(), law(), models(), questions()
    logs = records("conduit_actions")
    summary = []
    for row in records("conduit_service"):
        panel = row["panel"]
        target = path(panel, "events")
        file = path(panel)
        y, raw, ids, words, view = context(panel, queries)
        require(
            not target.exists()
            and digest(file) == row["action_sha"]
            and all(row[k] == v for k, v in ids.items()),
            "Changed or duplicate receipt",
        )
        base = setup(panel, words, y, prior, estimates)
        with np.load(file) as h:
            data = dict(h)
        local = [r for r in logs if r["panel"] == panel]
        events = audit(panel, base, view, observations(panel, y), fits, raw, data, local)
        with target.open("xb") as f:
            np.savez_compressed(f, **events)
        summary.append(
            dict(
                panel=panel,
                n=base.n,
                decisions=len(local),
                routes=len(ROUTES),
                steps=8 * base.n,
                sha=digest(target),
                size=target.stat().st_size,
            )
        )
        print("verified", panel, len(local), flush=True)
        del events, base, data, view, words, raw
    require(tuple(r["panel"] for r in summary) == tuple(PANELS), "Incomplete recheck")
    write("conduit_audit", summary)


if __name__ == "__main__":
    main()
