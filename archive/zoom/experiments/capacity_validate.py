"""After commitments are frozen, use the whole response table to check every chosen prefix."""

import numpy as np

from src.beacon import require
from src.beacon_record import digest
from src.capacity import CONTROL, EXTRA, NAMES, ROUTES, STUDIES, VOTES, Batches, proposals
from src.capacity_audit import Audit
from src.overtake import PREMIUMS
from src.overtake_trial import changes
from src.velocity_store import check_seals
from src.verdict_policy import PANELS

from .capacity_service import PRIOR, alternatives, path
from .common import write
from .dividend_estimate import models, setup
from .dividend_service import signal
from .nearby_stream import questions
from .overtake_select import law
from .pledge_service import context
from .reader_replay import records


def audit(base, view, raw, saved, local, panel):
    quote = view.quotes.access("equilibrium")
    pointer, values = proposals(base, quote)
    require(np.array_equal(saved["pointer"], pointer), "Changed first location")
    checker = Audit(base, raw)
    stored = dict(zip(CONTROL, saved["fixed"], strict=True))
    for u, v in PREMIUMS:
        checker.verify_fixed(u, v, EXTRA, stored)
    require(tuple(t["method"] for t in local) == NAMES, "Missing receipts")
    orders = {}
    for key, (route, budget, size) in STUDIES.items():
        batches = Batches.make(base.n, budget, size)
        tags = alternatives(key)
        rank, items = checker.get(values[ROUTES[route][0]], route, batches, tuple(tags))
        if not size:
            require(np.array_equal(orders.setdefault(route, rank), rank), "Budget changed order")
        for tag, a in items.items():
            name = tags[tag]
            k = NAMES.index(name)
            old = local[k]
            quote.audit(pointer, a.act.mask, a.code)
            rec = dict(
                **signal(panel, name, a, quote, float(old["seconds"])),
                **changes(base, PRIOR, a),
                issued_by=key,
            )
            require(
                {x: str(z) for x, z in rec.items()} == {x: str(z) for x, z in old.items()}
                and np.array_equal(a.act.mask, saved["mask"][k])
                and np.array_equal(a.act.trace, saved["trace"][k])
                and np.array_equal(a.code, saved["code"][k]),
                "Causal schedule disagrees with sorted events",
            )
    require(tuple(orders) == tuple(ROUTES), "Missing event lists")
    return dict(
        order=np.stack(list(orders.values())).astype(np.int32),
        code=np.stack([checker.code[k] for k in VOTES]),
        path=checker.path.order.astype(np.uint8),
    )


def main():
    check_seals("CAPACITY-PLAN", "CAPACITY-CODE", "CAPACITY-SERVICE")
    logs = records("capacity_actions")
    estimates, prior, queries = models(), law(), questions()
    summary = []
    for row in records("capacity_service"):
        panel = row["panel"]
        target = path(panel, "events")
        file = path(panel)
        y, raw, ids, words, view = context(panel, queries)
        require(
            not target.exists()
            and digest(file) == row["action_sha"]
            and all(row[k] == v for k, v in ids.items()),
            "Changed opening or existing archive",
        )
        base = setup(panel, words, y, prior, estimates)
        local = [r for r in logs if r["panel"] == panel]
        with np.load(file) as h:
            saved = dict(h)
        items = audit(base, view, raw, saved, local, panel)
        with target.open("xb") as f:
            np.savez_compressed(f, **items)
        summary.append(
            dict(
                panel=panel,
                n=base.n,
                decisions=len(local),
                controls=len(CONTROL),
                routes=len(ROUTES),
                steps=8 * base.n,
                sha=digest(target),
                size=target.stat().st_size,
            )
        )
        print("verified", panel, len(local), len(CONTROL), flush=True)
        del items, base, saved, view, words, raw
    require(tuple(r["panel"] for r in summary) == tuple(PANELS), "Incomplete recheck")
    write("capacity_audit", summary)


if __name__ == "__main__":
    main()
