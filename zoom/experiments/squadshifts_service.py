"""Commit every allocation and prefix without importing answer labels for the four domains."""

import gc
import sys
from time import perf_counter as clock

import numpy as np

from src import accord, dividend_policy, pledge, rescue_policy
from src.beacon import require
from src.beacon_record import digest
from src.conduit_policy import CURRENT, MAIN, OLD, RANK, RETURN
from src.fusion import Decision
from src.squadshifts import PANELS
from src.squadshifts_observe import Replies, State, folder, load_paid
from src.squadshifts_rules import INDEPENDENT, METHODS, RETURNED, restore
from src.velocity_store import check_seals
from src.verdict_policy import Answer

from .common import write
from .conduit_data import models as forecast
from .conduit_service import serve
from .dividend_estimate import models
from .overtake_select import law
from .pledge_fit import schedule
from .pledge_service import forecasts
from .reader_replay import records
from .rescue_estimate import prepare
from .squadshifts_menu import control, menu, settings


def source(panel):
    if panel == "design":
        import orjson

        return orjson.loads((folder(panel).parent / "design.json").read_bytes())
    return next(r for r in records("squadshifts_device") if r["panel"] == panel)


def inputs(panel):
    row = source(panel)
    data = State.load(panel, row)
    f = folder(panel) / "proposals.npz"
    if panel in PANELS:
        stamp = next(r for r in records("squadshifts_proposals") if r["panel"] == panel)
        require(digest(f) == stamp["sha"], "Changed first offers")
    with np.load(f) as a:
        view = Replies(data.y, dict(a))
    raw = load_paid(panel, row, data.y)
    return data, view, raw


def outside(base, view, raw, prices):
    old = schedule()
    offer = pledge.Proposal.make(base, old)
    picks = prices.plan(offer)[0]
    rules = rescue_policy.plan(settings("rescue"))
    estimates = base.x.rich, base.x.weak
    items, fees = {}, {}
    for k in INDEPENDENT:
        endpoint = view.access("equilibrium")
        if k in rules:
            r, count = rules[k]
            reader = rescue_policy.Search(prepare(estimates, r.before, r.after_time), base.scores)
            result = reader.replay(raw, r, count)
        elif k == dividend_policy.PRIMARY:
            result = base.replay_selected(old, raw, endpoint)
        elif k == accord.PRIMARY:
            result = accord.Client(base, accord.Plan()).simulate(raw, endpoint)
        else:
            risk = offer.observe(base, endpoint, picks[k])
            reader = pledge.Continuation(base, old.policy, offer.j, risk)
            result = reader.execute(raw, endpoint)
        items[k] = result.checked(base.y)
        fees[k] = int(np.sum(endpoint.rank >= 0))
        if k in rules:
            require(fees[k] == 0, "Unexpected additional proposal")
        else:
            endpoint.audit(view.j, result.act.mask, result.code)
    return items, fees


def logs(panel, items, fees):
    result = []
    for k in METHODS:
        a = items[k]
        stopped = int(np.sum(a.act.mask == 0))
        required = fees[k]
        require(
            int(required) == required
            and 0 <= required <= len(a.code) + stopped
            and (RETURNED[k] == "main_locator" or stopped <= required)
            and (k not in (RANK, RETURN) or required == len(a.code) + stopped),
            "Wrong pricing",
        )
        row = a.summary(panel, k, 0.0)
        row.pop("seconds")
        result.append(dict(**row, stops=stopped, proposals=required, returning=RETURNED[k]))
    return result


def pack(panel, y, raw, job, details, other, fees):
    n = len(raw)
    given = {r["method"]: r for r in details}
    require(tuple(given) == CURRENT, "Missing plan")
    items = {}
    for i, k in enumerate(CURRENT):
        m = job["mask"][i]
        from src.beacon_field import POWERS

        act = Decision(m, job["trace"][i], (raw[:, :, 6] * ((m[:, None] & POWERS) > 0)).sum(1))
        items[k] = Answer(act, job["code"][i]).checked(y)
        fees[k] = given[k]["required"]
    items[OLD] = items[RETURN]
    fees[OLD] = n
    items.update(other)
    require(set(items) == set(METHODS) == set(fees), "Missing answer")
    stored = dict(
        mask=np.stack([items[k].act.mask for k in METHODS]),
        trace=np.stack([items[k].act.trace for k in METHODS]),
        code=np.stack([items[k].code for k in METHODS]),
        pointer=job["pointer"],
        price=job["price"],
        forecasts=job["forecasts"],
    )
    actions = logs(panel, restore(y, stored), fees)
    return stored, actions


def run(panel, prepared):
    prior, trees, fresh, prices = prepared
    start = clock()
    state, view, raw = inputs(panel)
    y, w = state.y, state.words
    base = control(y, w, view.maps, prior, trees)
    require(np.array_equal(base.p.argmax(1), view.j), "Changed first location")
    t = clock()
    job, details, batches, steps, opening = serve(panel, base, view, view.proposal, fresh, raw)
    a = clock()
    other, fees = outside(base, view, raw, prices)
    data, actions = pack(panel, y, raw, job, details, other, fees)
    b = clock()
    codes, stats = menu(panel, y, raw, w, view.maps, prior, base)
    dest = folder(panel) / "decision.npz"
    with dest.open("wb" if panel == "design" else "xb") as h:
        np.savez_compressed(h, **data, fixed=codes)
    summary = dict(
        panel=panel,
        n=len(raw),
        methods=len(METHODS),
        fixed=len(codes[0]),
        sha=digest(dest),
        size=dest.stat().st_size,
        preparation=t - start,
        pricing=opening,
        queues=a - t,
        independent=b - a,
        total=clock() - start,
    )
    require(actions[0]["method"] == MAIN and actions[0]["reads"] == len(raw), "Wrong primary")
    print(
        panel, len(raw), actions[0]["stops"], len(codes[0]), round(summary["total"], 3), flush=True
    )
    return summary, actions, details, batches, steps, stats


def main(pilot=False):
    check_seals(
        "SQUADSHIFTS-PLAN",
        "SQUADSHIFTS-MENU-CODE",
        "SQUADSHIFTS-PARITY",
        "CONDUIT-CODE",
        "CONDUIT-FIT",
        "PLEDGE-SERVICE-CODE",
        "ACCORD-SERVICE-CODE",
        "RESCUE-SERVICE",
        "CAPACITY-CODE",
        "DIVIDEND-SELECT",
    )
    if not pilot:
        check_seals("SQUADSHIFTS-OPEN", "SQUADSHIFTS-OPEN-CODE", "SQUADSHIFTS-SERVICE-CODE")
    prepared = law(), models(), forecast(), forecasts()
    services, receipts, detail, rounds, batches, archive = [], [], [], [], [], []
    for panel in ("design",) if pilot else PANELS:
        summary, actions, logs, calls, steps, stats = run(panel, prepared)
        services.append(summary)
        receipts.extend(actions)
        detail.extend(logs)
        rounds.extend(steps)
        batches.extend(calls)
        archive.append(stats)
        gc.collect()
    for name, rows in (
        ("service", services),
        ("actions", receipts),
        ("queues", detail),
        ("rounds", rounds),
        ("batches", batches),
        ("menu", archive),
    ):
        if pilot:
            import csv

            with (folder("design") / (name + ".csv")).open("w") as f:
                out = csv.DictWriter(f, fieldnames=rows[0].keys())
                out.writeheader()
                out.writerows(rows)
        else:
            write("squadshifts_" + name, rows)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["pilot"]), "Usage: [pilot]")
    main(len(sys.argv) == 2)
