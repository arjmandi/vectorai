"""Development only. Screen the purchase rule separately from the terminal answer ranking."""

import json
import sys
import time
from dataclasses import asdict, replace
from itertools import product

import numpy as np
import pandas as pd

from src.data import OUT, RESULTS
from src.displacement_bids import (
    AIMS,
    CAPS,
    FAMILIES,
    FIRST_LIMITS,
    INITIAL,
    ORIGINAL,
    PREVIOUS,
    RANK,
    SCREENS,
    Plan,
    competition,
    estimate,
    forecasts,
    initialize,
    resolve,
    select,
)
from src.recovery import Context, norm

from .common import write
from .displacement_fit import SECOND, observation, pair
from .hard_batch import groups
from .recovery_fit import restore
from .value_read import Calls

PICK = OUT / "displacement.json"
TERMINAL = tuple(product((1.125, 1.5, 2.25), (0.0, -0.5), (-2.0, 0.0, 2.0), (0.0, 2.0, 4.0, 6.0)))


def bank(keys):
    return {k: (restore(k) if k in ("local", "answer", *PREVIOUS) else pair(k)) for k in keys}


def actions():
    for cap in CAPS:
        first = [f"fixed{i}" for i in range(5)] + [
            f"{k}-{v}" for k in INITIAL for v in FIRST_LIMITS if v <= cap
        ]
        for k, task in product(first, (*SECOND, *PREVIOUS)):
            for amount, risk in product(((0.0,) if task in PREVIOUS else (0.0, 0.25, 1.0)), RANK):
                yield Plan(k, task, amount, risk, cap)


def signature(c):
    return c.initial, c.task, c.harm, c.premium, c.cap, c.solver


def read(row):
    d = {k: row[k] for k in Plan.__dataclass_fields__}
    for v in ("cap", "premium"):
        d[v] = int(d[v])
    return Plan(**d)


def ranking(r, aim):
    return (r[aim], -r["score"], r["tokens"], r["name"])


def keep(rows):
    selected = {}
    for family, cap in product(FAMILIES, CAPS):
        subset = [r for r in rows if r["family"] == family and r["cap"] == cap]
        for aim in AIMS:
            h = {}
            for r in sorted(subset, key=lambda a, aim=aim: ranking(a, aim)):
                cfg = read(r)
                h[signature(cfg)] = replace(cfg, z=1.5, u=0.0, adjust=0.0, shift=0.0)
                if len(h) == 3:
                    break
            if len(h) != 3:
                raise ArithmeticError("Insufficient independent configurations")
            for cfg in h.values():
                for kind in ("direct", "core"):
                    c = replace(cfg, solver=kind)
                    selected[c.name] = c
    return list(selected.values())


def decide(rows):
    output = {}
    ids = {}

    def add(key, cfg):
        value = asdict(cfg)
        if cfg.name in output and output[cfg.name] != value:
            raise ValueError("Duplicate plan")
        output[cfg.name] = value
        ids[key] = cfg.name

    for family in FAMILIES:
        subset = [r for r in rows if r["family"] == family]
        for aim in AIMS:
            label = f"{family}_{aim}"
            results = []
            for cap in CAPS:
                r = min(
                    (v for v in subset if v["cap"] == cap), key=lambda v, aim=aim: ranking(v, aim)
                )
                add(f"{label}_{cap}", read(r))
                results.append(r)
            choice = min(results, key=lambda v, aim=aim: (v[aim], v["cap"], v["name"]))
            add(label, read(choice))
    for aim, part in product(AIMS, ("", "_128")):
        name = f"integral_{aim}{part}"
        cfg = Plan(**output[ids[name]])
        for key, plan in [
            ("positive", replace(cfg, harm=0.0)),
            ("no_premium", replace(cfg, premium=0)),
            ("half_premium", replace(cfg, premium=cfg.premium // 2)),
            ("instant", replace(cfg, task="instant")),
            ("original", replace(cfg, z=ORIGINAL[0], u=0.0, adjust=0.0, shift=0.0)),
            ("other_solver", replace(cfg, solver="core" if cfg.solver == "direct" else "direct")),
            ("previous", replace(cfg, task="need", harm=0.0)),
        ]:
            add(name + "_use_" + key, plan)
    PICK.write_text(json.dumps(dict(keys=ids, plans=output), indent=2, sort_keys=True) + "\n")
    for key in ("integral_protected", "integral_ordinary", "integral_protected_128"):
        print(key, ids[key], flush=True)


def chosen():
    a = json.loads(PICK.read_bytes())
    plans = {k: Plan(**v) for k, v in a["plans"].items()}
    assert set(plans) == set(a["keys"].values()) and all(k == v.name for k, v in plans.items())
    return a["keys"], plans


class Replay:
    def __init__(self, split):
        self.a = a = Calls(split)
        self.c = c = Context(a.a)
        self.blocks = groups(a.a, split)
        self.full = a.raw[:, :, -1, :5]
        self.winner = np.argmax(a.a["prior"] + 1.5 * norm(self.full), 1)
        self.n = c.n
        self.bench = self.grades(self.winner, np.full(c.n, 4, "i"))
        self.loaded = bank(("answer", "local", "lift", "extend", *PREVIOUS, *SECOND))
        self.valuations = {k: estimate(c, k, self.loaded) for k in INITIAL}
        self.start = {}
        self.cache = {}

    def grades(self, j, w):
        value = self.a.answers[self.c.r, j, w, 1].astype(float)
        return dict(
            f1=value.mean(),
            hit=self.a.gold[self.c.r, j].mean(),
            late=value[self.a.late].mean(),
            hard=value[self.a.hard].mean(),
        )

    def prefix(self, cfg):
        key = cfg.initial, cfg.cap if cfg.initial.startswith("fixed") else 0
        if key not in self.start:
            value = self.valuations.get(cfg.initial.split("-")[0])
            w = initialize(self.c, cfg.initial, cfg.cap, self.blocks, value)
            self.start[key] = w, observation(self.c, self.a, w)
        return self.start[key]

    def forecast(self, cfg, w, y):
        key = (w.tobytes(), cfg.task)
        if key not in self.cache:
            self.cache[key] = forecasts(self.c, cfg.task, w, y, self.loaded)
        return self.cache[key]

    def payment(self, cfg):
        c = self.c
        w, y = self.prefix(cfg)
        prediction = self.forecast(cfg, w, y)
        active = select(c, cfg, w, prediction, self.blocks)
        paid = np.full_like(self.full, np.nan)
        paid[active] = self.full[active]
        first = c.front[c.r, w]
        costs = first + (active * c.full).sum(1)
        calls = (w > 0) + active.sum(1)
        view = competition(c, w, y, active, paid)
        return w, y, active, view, costs, calls

    def screen(self, cfg, rules):
        c = self.c
        w, y, active, view, costs, calls = self.payment(cfg)
        revisit = active[c.r, c.first] & (w > 0)
        tokens, count = costs.mean(), calls.mean()
        bill, duplicate = c.front[c.r, w].mean(), revisit.mean()
        for rule in rules:
            j, a = resolve(c, w, active, view, rule)
            s = self.grades(j, a)
            loss = {k: max(0.0, self.bench[k] - s[k] - 0.01) for k in self.bench}
            ordinary = loss["f1"] + loss["hit"]
            protected = ordinary + 0.15 * (loss["late"] + loss["hard"])
            b = replace(cfg, z=rule[0], u=rule[1], adjust=rule[2], shift=rule[3])
            yield dict(
                name=b.name,
                family=b.family,
                **asdict(b),
                **s,
                score=s["f1"] + 0.25 * s["hit"],
                tokens=tokens,
                first=bill,
                calls=count,
                repeated=duplicate,
                ordinary=ordinary,
                protected=protected,
            )


def run(phase):
    if phase == "screen":
        configs, grid = list(actions()), SCREENS
    elif phase == "final":
        rows = pd.read_csv(RESULTS / "displacement_screen.csv", float_precision="round_trip")
        configs, grid = keep(rows.to_dict("records")), TERMINAL
    elif phase == "pilot":
        configs, grid = list(actions())[::237], SCREENS
    else:
        raise ValueError("Check phase")
    replay = Replay("check")
    print("start", phase, replay.bench, len(configs), len(grid), flush=True)
    table = []
    tick = time.perf_counter()
    for i, c in enumerate(configs):
        table.extend(replay.screen(c, grid))
        if (i + 1) % (max(5, len(configs) // 20)) == 0:
            print(phase, i + 1, len(table), round(time.perf_counter() - tick, 2), flush=True)
    if phase == "pilot":
        return
    write("displacement_" + phase, table)
    if phase == "final":
        decide(table)


if __name__ == "__main__":
    run(*sys.argv[1:])
