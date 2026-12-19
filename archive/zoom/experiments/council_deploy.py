"""Replay the three operating points with the available forecasts only."""

import sys

import numpy as np

from src.council import NAMES, STEPS, proposals
from src.council_routes import GOALS, STOPS, completed, fixed, ref, route
from src.crest import curve, ensure, human, until_twice
from src.velocity_store import check_seals

from .council_fit import readout
from .council_inputs import data as load_split
from .council_inputs import entries, write
from .horizon_replay import rows
from .velocity_select import load_models


def group(p, method, goal, block, stage):
    ensure(block.shape == (len(p["book"]), 4) and stage.shape == p["book"].shape)
    for i in np.unique(p["book"]):
        take = p["book"] == i
        n = int(take.sum())
        ops, agree, correct, hard = map(int, block[take].sum(0))
        hit = p["teacher"][take] == p["human"][take]
        a = block[take, 2].astype(bool)
        yield dict(
            method=method,
            goal=goal,
            article=i,
            n=n,
            difficult=int(p["hard"][take].sum()),
            ops=ops,
            same=agree,
            correct=correct,
            hard=hard,
            fixed=int((a & ~hit).sum()),
            lost=int((~a & hit).sum()),
            layers=int(np.array(STOPS)[stage[take]].sum()),
            exits=int((stage[take] < STEPS).sum()),
        )


def potential(p, a):
    unit = p["unit"]
    b = ref(p)
    n = b["n"]
    full = 36 * int(unit.sum())
    v = a.answer
    last = p["teacher"]
    h = p["human"]
    s = np.column_stack([v, last])
    d = np.array(STOPS)
    first = np.where(s == last[:, None], d, 37).min(1)
    ensure(first.max() <= 36)
    best = np.where(s == h[:, None], d, 37).min(1)
    gains = curve(
        [((36 - int(m)) * int(u), 24 * int(u)) for m, u in zip(first, unit, strict=True)], n
    )
    fees = [
        (None if m == 37 else int(m - 12) * int(u), bool(k))
        for m, u, k in zip(best, unit, p["hard"], strict=True)
    ]
    price = human(fees, b["correct"] - n // 100, b["hard"] - b["difficult"] // 100)
    low = full // 3 + price["hard_fee"] + price["rest_fee"]
    high = full - gains[n // 100]
    return dict(
        method=a.name,
        n=n,
        unit=int(unit.sum()),
        native=b["ops"],
        same12=int((first == 12).sum()),
        same24=int((first <= 24).sum()),
        good12=int((best == 12).sum()),
        good24=int((best <= 24).sum()),
        available=int((best <= 36).sum()),
        exact=full - gains[0],
        exact_ratio=b["ops"] / (full - gains[0]),
        allowed=high,
        allowed_ratio=b["ops"] / high,
        needed=until_twice(gains, full, b["ops"]),
        human=low,
        human_ratio=b["ops"] / low,
    )


def control(p, offers):
    for k, data in completed(p):
        yield from group(p, k, "static", data, np.full(len(data), STEPS))
    for a in offers:
        for i, (k, data) in enumerate(fixed(p, a)):
            yield from group(p, k, "static", data, np.full(len(data), i))


def selectors(p, offers, choice, split):
    val = {(x["method"], x["goal"]): x for x in entries("val")}
    extra = []
    leaders = []
    for a in offers:
        for g in GOALS:
            cfg = choice["rules"][a.name][g]
            stage, block = route(p, a, **cfg)
            votes = np.column_stack([a.answer, p["teacher"]])
            answers = votes[np.arange(len(votes)), stage]
            ensure(np.array_equal(answers == p["teacher"], block[:, 1].astype(bool)))
            if split == "val":
                row = val[a.name, g]
                ensure(
                    [int(row[k]) for k in ("ops", "same", "correct", "hard")]
                    == block.sum(0).tolist()
                )
            leaders.extend(group(p, a.name, g, block, stage))
            for j, d in enumerate(STOPS):
                take = stage == j
                z = block[take].sum(0)
                hit = p["teacher"][take] == p["human"][take]
                right = answers[take] == p["human"][take]
                extra.append(
                    dict(
                        method=a.name,
                        goal=g,
                        depth=d,
                        n=take.sum(),
                        difficult=p["hard"][take].sum(),
                        same=z[1],
                        correct=z[2],
                        hard=z[3],
                        ops=z[0],
                        fixed=int((right & ~hit).sum()),
                        lost=int((~right & hit).sum()),
                    )
                )
    return leaders, extra


def verify(blocks):
    saved = {(r["name"], int(r["article"])): r for r in rows("replay") if r["kind"] == "stop"}
    ensure(len(saved) == 86 * 58)
    for r in blocks:
        key = r["method"], int(r["article"])
        if key in saved:
            other = saved.pop(key)
            for k in ("ops", "n", "same", "correct", "hard", "fixed", "lost"):
                ensure(r[k] == int(other["hard_correct" if k == "hard" else k]))
    ensure(not saved)


def run(split):
    check_seals("COUNCIL-LAW", "COUNCIL-TRAINER", "COUNCIL-CHOICE", "COUNCIL-FIT", "COUNCIL-INPUTS")
    choice, params = readout()
    gates, _ = load_models()
    p = load_split(split)
    offers = list(proposals(p["scores"], params, gates))
    ensure(tuple(v.name for v in offers) == NAMES)
    for a in offers:
        ensure((a.answer[:, :, None] == p["scores"].argmax(3)).any(2).all())
    voters, extra = selectors(p, offers, choice, split)
    controls = list(control(p, offers))
    ensure(len(controls) * 42 == len(voters) * (len(NAMES) * STEPS + 2))
    print(split, "checked", len(controls), len(voters), flush=True)
    if split == "val":
        return
    verify(controls)
    write("test_books", controls + voters)
    write("test_stages", extra)
    write("test_potential", [potential(p, a) for a in offers])


if __name__ == "__main__":
    ensure(sys.argv[1:] in (["val"], ["test"]))
    run(sys.argv[1])
