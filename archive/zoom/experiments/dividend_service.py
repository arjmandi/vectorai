"""Replay each policy through two auditable callbacks, with assessment answers unavailable."""

import json
from hashlib import sha256
from time import perf_counter as clock

import numpy as np

from src.beacon import full_fees, require
from src.beacon_field import POWERS
from src.beacon_record import digest
from src.data import OUT
from src.dividend import address, separate
from src.dividend_model import HOME
from src.dividend_policy import OPENINGS, ORDER, ZERO, plan
from src.fusion import Decision
from src.overtake import FEES
from src.overtake_trial import changes
from src.rank_forecast import opening
from src.tilt import weights
from src.velocity_store import check_seals
from src.verdict_policy import PANELS, Answer

from .common import write
from .dividend_data import inputs
from .dividend_estimate import models, setup
from .nearby_stream import questions, streams
from .overtake_select import info, law
from .reader_replay import records
from .verdict_service import capture

CONFIG = OUT / "dividend-settings.json"
CURRENT = ORDER + ZERO
CONTROL = dict(zip(ZERO, OPENINGS, strict=True))


def opening_for(name, plans):
    if name in CONTROL:
        return CONTROL[name]
    return plans[name].quote, plans[name].site


def decision(name, plans, p, y, lead):
    quote, site = opening_for(name, plans)
    j = address(p, lead, site)
    if name in CONTROL:
        return quote, j, np.ones(len(j), bool)
    rule = plans[name].policy
    w = weights(opening(y), rule.u, rule.v)
    seen = separate(p, w, j)[0] <= FEES[rule.start]
    return quote, j, seen


def signal(panel, name, ans, q, elapsed):
    used = q.rank >= 0
    return dict(
        **ans.summary(panel, name, elapsed),
        calls=int(used.sum()),
        extra=int(used.sum()) if not name.startswith("one_main_") else 0,
        discarded=int((used & (ans.act.mask > 0)).sum()),
        quote_sha=sha256(q.rank.tobytes() + q.packet[used].tobytes()).hexdigest(),
    )


def serve(panel, reader, archive, plans, raw):
    items = {}
    logs = []
    cache = {}
    n = reader.n
    i = np.arange(n)
    for name in CURRENT:
        t = clock()
        quote, site = opening_for(name, plans)
        if name in CONTROL:
            j = address(reader.p, reader.x.leader, site)
            endpoint = archive.quotes.access(quote)
            endpoint(i, j)
            act = Decision(np.zeros(n, np.uint8), np.zeros(n, np.uint32), np.zeros(n, float))
            ans = Answer(act, (2 * j).astype(np.uint8)).checked(reader.y)
            elapsed = clock() - t
            diff = dict(reordered=0, different_set=0, changed_steps=0)
            original = "run"
            meta = signal(panel, name, ans, endpoint, elapsed)
        elif plans[name] in cache:
            original, ans, source, diff = cache[plans[name]]
            meta = dict(source, method=name, seconds=0.0)
        else:
            rule = plans[name]
            endpoint = archive.quotes.access(quote)
            ans = reader.replay_selected(rule, raw, endpoint)
            elapsed = clock() - t
            diff = changes(reader, rule.policy, ans)
            original = "run"
            meta = signal(panel, name, ans, endpoint, elapsed)
            cache[rule] = (name, ans, meta, diff)
        items[name] = ans
        logs.append(dict(**meta, obtained=original, **diff))
    return items, logs


def store(panel, items, reader):
    file = HOME / ("trace-" + panel + ".npz")
    require(not file.exists() and tuple(items) == CURRENT, "Existing or incomplete trace")
    arrays = dict(
        prob=reader.p,
        leader=reader.x.leader,
        mask=np.stack([a.act.mask for a in items.values()]),
        trace=np.stack([a.act.trace for a in items.values()]),
        code=np.stack([a.code for a in items.values()]),
    )
    with file.open("xb") as f:
        np.savez_compressed(f, **arrays)
    return dict(action_sha=digest(file), size=file.stat().st_size)


def restore(data, logs, y, ids, plans, archive):
    from src.beacon import locate

    panel = data["panel"]
    file = HOME / ("trace-" + panel + ".npz")
    require(
        digest(file) == data["action_sha"]
        and int(data["size"]) == file.stat().st_size
        and all(data[k] == v for k, v in ids.items()),
        "Changed receipts",
    )
    old = [r for r in logs if r["panel"] == panel]
    require(tuple(r["method"] for r in old) == CURRENT, "Changed order")
    with np.load(file) as f:
        p, lead = f["prob"], f["leader"]
        mask, trace, code = f["mask"], f["trace"], f["code"]
    require(
        np.array_equal(lead, locate(y))
        and mask.shape == trace.shape == code.shape == (len(CURRENT), PANELS[panel]),
        "Unexpected shapes",
    )
    fees = full_fees(y)
    items = {}
    for k, name in enumerate(CURRENT):
        billed = (fees * ((mask[k, :, None] & POWERS) > 0)).sum(1)
        act = Decision(mask[k], trace[k], billed)
        ans = Answer(act, code[k]).checked(y)
        quote, j, used = decision(name, plans, p, y, lead)
        endpoint = archive.quotes.access(quote)
        i = np.flatnonzero(used)
        if len(i):
            endpoint(i, j[i])
        endpoint.audit(j, mask[k], code[k])
        row = signal(panel, name, ans, endpoint, float(old[k]["seconds"]))
        require(
            all(str(old[k][key]) == str(v) for key, v in row.items()),
            "Changed source, quote or verification receipt",
        )
        if name in CONTROL:
            require(not mask[k].any(), "Zero-cost alternative purchased a passage")
        items[name] = ans
    return items, p, lead


def main():
    check_seals(
        "DIVIDEND-PLAN",
        "DIVIDEND-SELECT",
        "DIVIDEND-DESIGN",
        "DIVIDEND-SERVICE-CODE",
        "FEATHER-QUOTE",
        "RESCUE-SERVICE",
        "OVERTAKE-SELECT",
    )
    plans = plan(json.loads(CONFIG.read_bytes()))
    forecasts = models()
    prior = law()
    require(
        records("overtake_scores") == [{k: str(v) for k, v in r.items()} for r in info(prior)],
        "Different response distribution",
    )
    queries = questions()
    actions = []
    tables = []
    for panel, n in PANELS.items():
        start = clock()
        y, raw, ids = capture(panel)
        words = streams(panel, y, queries)
        archive = inputs(panel, y, words)
        reader = setup(panel, words, y, prior, forecasts)
        prepared = clock()
        items, logs = serve(panel, reader, archive, plans, raw)
        served = clock()
        stamp = store(panel, items, reader)
        tables.append(
            dict(
                panel=panel,
                n=n,
                policies=len(items),
                **ids,
                **stamp,
                setup=prepared - start,
                replay=served - prepared,
                total=clock() - start,
            )
        )
        actions.extend(logs)
        print(
            panel,
            n,
            len(logs),
            logs[0]["reads"],
            logs[0]["calls"],
            round(clock() - start, 3),
            flush=True,
        )
        del reader, items, words, archive
    write("dividend_service", tables)
    write("dividend_actions", actions)
    require(
        len(records("dividend_actions")) == len(PANELS) * len(CURRENT),
        "Incomplete output",
    )


if __name__ == "__main__":
    main()
