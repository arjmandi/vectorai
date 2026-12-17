"""Collect every decision before attaching any references. Only observations may drive actions."""

from time import perf_counter as clock

import numpy as np

from src.accord import CONTROL, CURRENT, FIXED, NAMES, PLANS, PRIMARY, Client, fixed
from src.beacon import full_fees, require
from src.beacon_field import POWERS, SIZE
from src.beacon_record import digest
from src.data import CACHE
from src.dividend import separate
from src.dividend_policy import PRIMARY as PREVIOUS
from src.fusion import Decision
from src.overtake import FEES, PREMIUMS
from src.overtake_trial import changes
from src.rank_forecast import opening
from src.tilt import weights
from src.trail import Access
from src.velocity_store import check_seals
from src.verdict_policy import PANELS, Answer

from .common import write
from .dividend_estimate import models, setup
from .dividend_service import signal
from .nearby_stream import questions
from .overtake_select import law
from .pledge_fit import schedule
from .pledge_service import FIELDS, context
from .reader_replay import records

HOME = CACHE / "accord"
ZERO = dict(reordered=0, different_set=0, changed_steps=0)


def act(panel, base, raw, view):
    items, log = {}, {}
    same_path = {}
    for key, plan in PLANS.items():
        t = clock()
        client = Client(base, plan)
        quote = view.quotes.access("equilibrium")
        answer = client.simulate(raw, quote)
        elapsed = clock() - t
        row = signal(panel, key, answer, quote, elapsed)
        record = tuple(row[k] for k in ("mask_sha", "order_sha", "quote_sha"))
        cost = plan.eta, plan.start, plan.step
        require(record == same_path.setdefault(cost, record), "Voting changed acquisition")
        items[key] = answer
        log[key] = dict(**row, **changes(client, client.rule.policy, answer))
    previous = next(
        r for r in records("dividend_actions") if r["panel"] == panel and r["method"] == PREVIOUS
    )
    require(
        all(str(log[CONTROL][key]) == previous[key] for key in FIELDS), "Did not replay control"
    )
    adaptive = clock()
    for u, v in PREMIUMS:
        endpoint = Access(raw)
        blank = view.quotes.access("equilibrium")
        for key, reply in fixed(base, u, v, endpoint):
            require(
                key not in items and (SIZE[reply.act.mask] == FIXED[key][-1]).all(),
                "Repeated or variable control",
            )
            items[key] = reply
            # All fixed prefixes are produced together. Account for wall time once in service.
            log[key] = dict(**signal(panel, key, reply, blank, 0.0), **ZERO)
    require(set(items) == set(log) == set(CURRENT), "Incomplete readers")
    return [items[k] for k in CURRENT], [log[k] for k in CURRENT], adaptive


def path_for(panel):
    require(panel in PANELS, "Unrecognized panel")
    return HOME / f"actions-{panel}.npz"


def store(file, items, p):
    with file.open("xb") as f:
        np.savez_compressed(
            f,
            p=p,
            mask=np.stack([a.act.mask for a in items]),
            trace=np.stack([a.act.trace for a in items]),
            code=np.stack([a.code for a in items]),
        )
    return dict(action_sha=digest(file), size=file.stat().st_size)


def restore(row, logs, y, ids, view):
    panel = row["panel"]
    file = path_for(panel)
    n = PANELS[panel]
    require(
        digest(file) == row["action_sha"]
        and file.stat().st_size == int(row["size"])
        and all(row[k] == value for k, value in ids.items()),
        "Changed observations or recorded decisions",
    )
    with np.load(file) as f:
        p = f["p"]
        mask, trace, code = f["mask"], f["trace"], f["code"]
    require(
        mask.shape == trace.shape == code.shape == (len(CURRENT), n)
        and trace.dtype == np.uint32
        and p.shape == (n, 8)
        and ((p > 0) & (p < 1)).all()
        and (p.sum(1) <= 1 + 1e-12).all(),
        "Changed decision dimensions or probabilities",
    )
    j = p.argmax(1)
    ranking = opening(y)
    w = weights(ranking, 2, 8)
    away = separate(p, w, j)[0]
    fee = full_fees(y)
    previous = [r for r in logs if r["panel"] == panel]
    require(tuple(s["method"] for s in previous) == CURRENT, "Missing receipts")
    controls = {
        (u, v): np.argsort(-p * weights(ranking, u, v), axis=1, kind="stable").astype(np.uint32)
        for u, v in PREMIUMS
    }
    answers = {}
    for k, key in enumerate(CURRENT):
        billed = (fee * ((mask[k, :, None] & POWERS) > 0)).sum(1)
        act = Decision(mask[k], trace[k], billed)
        answer = Answer(act, code[k]).checked(y)
        endpoint = view.quotes.access("equilibrium")
        if key in PLANS:
            plan = PLANS[key]
            i = np.flatnonzero(plan.eta * away <= FEES[plan.start])
            if len(i):
                endpoint(i, j[i])
        else:
            u, v, _, depth = FIXED[key]
            order = controls[u, v][:, :depth]
            expected = np.sum((order + 1) << (4 * np.arange(depth, dtype=np.uint32)), axis=1)
            require(np.array_equal(trace[k], expected), "Incorrect fixed order")
        endpoint.audit(j, mask[k], code[k])
        restored = signal(panel, key, answer, endpoint, float(previous[k]["seconds"]))
        require(
            all(str(previous[k][label]) == str(v) for label, v in restored.items()),
            "Inconsistent usage or answer",
        )
        answers[key] = answer
    return answers, j


def main():
    check_seals(
        "ACCORD-PLAN",
        "ACCORD-SERVICE-CODE",
        "DIVIDEND-SELECT",
        "DIVIDEND-FIT",
        "DIVIDEND-SERVICE",
        "DIVIDEND-SERVICE-CODE",
        "PLEDGE-SERVICE-CODE",
        "FEATHER-QUOTE",
        "RESCUE-SERVICE",
        "OVERTAKE-SELECT",
    )
    require(PLANS[CONTROL].schedule() == schedule(), "Earlier policy changed")
    HOME.mkdir(exist_ok=True)
    require(not any(path_for(p).exists() for p in PANELS), "Existing assessment decisions")
    predictors, queries, prior = models(), questions(), law()
    services, decisions = [], []
    for panel, n in PANELS.items():
        start = clock()
        file = path_for(panel)
        y, raw, ids, words, view = context(panel, queries)
        base = setup(panel, words, y, prior, predictors)
        prepared = clock()
        items, logs, boundary = act(panel, base, raw, view)
        served = clock()
        stamp = store(file, items, base.p)
        services.append(
            dict(
                panel=panel,
                n=n,
                adaptive=len(NAMES),
                fixed=len(FIXED),
                **ids,
                **stamp,
                setup=prepared - start,
                replay=boundary - prepared,
                controls=served - boundary,
                total=clock() - start,
            )
        )
        decisions.extend(logs)
        r = logs[CURRENT.index(PRIMARY)]
        print(panel, n, r["reads"], r["calls"], round(clock() - start, 3), flush=True)
        del base, raw, items, words, view
    write("accord_service", services)
    write("accord_actions", decisions)


if __name__ == "__main__":
    main()
