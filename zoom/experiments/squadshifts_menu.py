"""Rebuild all 6,346 fixed-depth options from the frozen estimators, before grading."""

import json
from hashlib import sha256
from time import perf_counter as clock

import numpy as np

from src import (
    accord,
    capacity,
    overtake_trial,
    rescue_fixed,
    scout,
    tilt,
    tilt_trial,
    verdict_policy,
    yardstick,
)
from src.beacon import locate, require
from src.beacon_field import ordered
from src.beacon_search import STATIC
from src.conduit_bench import ALL
from src.conduit_policy import FREE
from src.data import OUT
from src.dividend import Context, address
from src.dividend_policy import FREE as OPEN
from src.dividend_policy import OPENINGS, Opening
from src.gather import lexical
from src.nearby import VIEWS
from src.nearby_model import Models
from src.opportunity_net import distribution
from src.overtake import PREMIUMS, Reader
from src.rescue_policy import added
from src.trail import Access
from src.verdict import READOUTS, play

from .beacon_select import frozen
from .gather_grade import access
from .nearby_compare import get
from .rescue_estimate import initial, prepare
from .value_read import models


def control(y, words, maps, law, estimates):
    base = prepare(initial(y, words, maps), 0.75, 1.0)
    context = Context.make(y, words.features(y, "bag"), maps)
    return Opening(base, law, context, estimates)


def settings(stem):
    return json.loads((OUT / (stem + "-settings.json")).read_bytes())


def original(y, raw, words, law):
    est = frozen()(y)
    rx = distribution(models("8-4694"), y, 8).verify()
    plan = verdict_policy.settings(settings("verdict"))
    predictor = plan[verdict_policy.MATCH].model(y, rx, est)
    out = {}
    for k in STATIC:
        rank = ordered(y, est, k)
        endpoint = Access(raw)
        journey = play(y, predictor, endpoint, "two", count=8, rank=rank)
        endpoint.match(journey.action)
        for prefix, term in (("", "fixed"), ("utility_", "utility")):
            for depth, z in enumerate(journey.answer[:, :, READOUTS.index(term)].T):
                out[prefix + k + "_" + str(depth)] = z
    limit = tilt_trial.plan(settings("tilt"))[tilt_trial.SAME]
    # The fixed-depth arm reads x.y, x.pointer and x.est only.
    from types import SimpleNamespace

    x = SimpleNamespace(y=y, est=est, n=len(raw), pointer=locate(y))
    for k in tilt_trial.RANKS:
        rank = None if k == "priority" else ordered(y, est, k)
        for depth in range(9):
            a = tilt.access(x, limit, raw, count=depth, rank=rank).checked(y)
            out[f"tilt_{k}_{depth}"] = a.code
    configured = overtake_trial.plan(settings("overtake"))
    rule = configured[overtake_trial.SAME][0]
    reader = Reader(get(rule.view).observe(y, words), law)
    for k in overtake_trial.FIXED:
        policy, count = configured[k]
        require(policy.view == rule.view, "Unknown ranking")
        out[k] = reader.replay(raw, policy, count).checked(y).code
    keys = overtake_trial.BENCH
    require(set(out) == set(keys), "Wrong legacy menu")
    return np.stack([out[k] for k in keys], axis=1)


def flatten(codes):
    return np.asarray(codes).transpose(1, 0, 2, 3).reshape(len(codes[0]), -1)


def ranks(y, raw, words, maps, base):
    n = len(raw)
    for profiles, views in ((yardstick.PROFILES, VIEWS), (scout.PROFILES, (*scout.ORDERED, "raw"))):
        lex = lexical(y, words)
        source = {}
        for view in views:
            if profiles is yardstick.PROFILES:
                source[view] = Models(view, ("source",)).observe(y, words).values["source"]
            elif view == "raw":
                source[view] = scout.raw_rank(maps)
            else:
                source[view] = access(view).observe(y, words, maps, lex).values["source"]
        orders, codes = zip(
            *(yardstick.replay(y, source[k], u, v, raw) for k, u, v in profiles), strict=True
        )
        orders, codes = np.stack(orders), np.stack(codes)
        yardstick.validate(y, raw, orders, codes, profiles=profiles)
        yield flatten(codes)
    orders, codes = rescue_fixed.make(y, base.x.rich, base.x.weak, raw)
    i, j = np.indices((n, 8)).reshape(2, -1)
    update = added(base.x.weak.after(i, j, raw.reshape(-1, 7))).reshape(n, 8)
    rescue_fixed.validate(y, raw, orders, codes, update)
    yield flatten(codes)


def recent(y, raw, base):
    j = base.p.argmax(1)
    free = np.stack([2 * address(base.p, base.x.leader, kind) for q, kind in OPENINGS[:-1]], axis=1)
    require(free.shape == (len(raw), len(OPEN)), "Wrong zero menu")
    yield free.astype(np.uint8)
    for table, apply, wrapped in (
        (accord.FIXED, accord.fixed, True),
        (capacity.CONTROL, capacity.fixed, False),
    ):
        answers = {}
        for u, v in PREMIUMS:
            gate = Access(raw)
            for name, a in apply(base, u, v, gate):
                require(table[name][-1] == gate.round, "Fixed-depth drift")
                answers[name] = a.code if wrapped else a
            require(gate.round == 8 and np.all(gate.mask == 255), "Unverified fixed set")
        require(set(answers) == set(table), "Missing recent control")
        yield np.stack([answers[k] for k in table], axis=1)
    yield (2 * j[:, None]).astype(np.uint8)


def validate(table):
    n = len(table)
    require(
        n > 0
        and table.shape == (n, len(ALL))
        and table.dtype == np.uint8
        and np.all(table < 16)
        and ALL[-1] == FREE
        and len(ALL) == len(set(ALL)) == 6346,
        "Invalid menu",
    )
    for k in ("locator", "learned"):
        for j in (0, 8):
            require(
                np.array_equal(table[:, ALL.index(f"{k}_{j}")], table[:, j]), "Reference changed"
            )
    for group in (yardstick.EXTRA, scout.EXTRA, rescue_fixed.EXTRA):
        start = ALL.index(group[0])
        block = table[:, start : start + len(group)]
        require((block[:, ::9] == table[:, :1]).all(), "Missing zero-depth reply")
    require((table[:, -1] % 2 == 0).all(), "Expected a proposal")


def menu(panel, y, raw, words, maps, law, base):
    start = clock()
    sections = [original(y, raw, words, law)]
    early = clock()
    sections.extend(ranks(y, raw, words, maps, base))
    middle = clock()
    sections.extend(recent(y, raw, base))
    finish = clock()
    require(
        [a.shape[1] for a in sections] == [108, 1800, 1800, 1800, 5, 448, 384, 1], "Missing choice"
    )
    codes = np.ascontiguousarray(np.column_stack(sections))
    validate(codes)
    stats = dict(
        panel=panel,
        n=len(raw),
        methods=codes.shape[1],
        sha=sha256(codes.tobytes()).hexdigest(),
        earlier=early - start,
        ranks=middle - early,
        new=finish - middle,
        total=clock() - start,
    )
    return codes, stats
