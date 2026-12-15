"""Explore the frozen grid on check. No transfer or test evaluation in this program."""

import sys
import time
from dataclasses import asdict, dataclass, replace
from itertools import product

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.recovery import ATTENTION, OPEN, TARGETS, Context, Recipe, begin, norm

from .common import write
from .hard_batch import groups
from .recovery_fit import restore
from .value_read import Calls

CAPS = (80, 96, 112, 128, 144, 160, 192, 224, 256, 320, 384)
START = (64, 80, 96, 112, 128)
WEIGHTS = tuple(product((1.125, 1.5, 2.25, 3.0), (-0.5, 0.0, 0.5, 1.5), (-2.0, 0.0, 2.0)))
AIMS = ("match", "balanced", "worst", "utility")
KEYS = ("start", "task", "solver", "premium", "cap", "z", "u", "adjust")


def menu(cap):
    return [
        *(f"fixed{x}" for x in range(5)),
        *(f"{k}-{num}" for k in OPEN for num in START if num <= cap),
    ]


def price_grid():
    for cap in CAPS:
        for first in menu(cap):
            for task in (*TARGETS, "gap"):
                for solver in (
                    ("core", "once", "direct", "round", "bare")
                    if task == "need"
                    else ("core", "once", "direct")
                ):
                    for w in ATTENTION:
                        yield Recipe(first, task, solver, w, cap)


def identical(r):
    return (r.start, r.task, r.solver, r.premium, r.cap)


def row_recipe(r):
    return Recipe(*(getattr(r, k) for k in KEYS))


def shortlist(frame):
    keep = {}
    for _, g in frame.groupby(["cap", "task", "solver"], sort=False):
        selected = [g[k].idxmax() for k in AIMS]
        sub = g[g.start.str.startswith("fixed")]
        selected.append(sub["balanced"].idxmax())
        for j in selected:
            cfg = row_recipe(g.loc[j])
            keep[cfg.name] = cfg
    return list(keep.values())


@dataclass
class Payment:
    w: np.ndarray
    reply: np.ndarray
    paid: np.ndarray
    mask: np.ndarray
    copied: np.ndarray
    stats: dict


class Study:
    def __init__(self, split):
        self.split = split
        self.s = t = Calls(split)
        self.c = ctx = Context(t.a)
        self.blocks = groups(t.a, split)
        self.models = {k: restore(k) for k in (*OPEN, *TARGETS)}
        self.bids = {k: ctx.bids(self.models[k]) for k in OPEN}
        self.ready = {}
        self.forecast = {}
        self.full = full = t.raw[:, :, 3, :5]
        self.reference = win = (t.a["prior"] + 1.5 * norm(full)).argmax(1)
        self.ends = full[ctx.r, win, :2]
        self.champion = win == ctx.first
        self.full_row = self.metrics(win, np.full(t.n, 4, "i"))
        self.level = np.array([self.full_row[k] for k in ("f1", "hit", "hard", "late")])

    def metrics(self, pick, width):
        grade = self.s.answers[self.c.r, pick, width, 1].astype(float)
        hit = self.s.gold[self.c.r, pick]
        hard = grade[self.s.hard].mean()
        late = grade[self.s.late].mean()
        return dict(f1=grade.mean(), hit=hit.mean(), hard=hard, late=late)

    def opener(self, start, cap):
        """Counterfactual inputs are visible only for designated opening addresses."""
        c = self.c
        label = (start, cap if start.startswith("fixed") else 0)
        if label not in self.ready:
            w = c.start(start, cap, self.blocks, self.bids.get(start.split("-")[0]))
            obs = begin(c, w, lambda i, j, v: self.s.raw[i, j, v - 1, :5])
            self.ready[label] = (w, obs)
        return self.ready[label]

    def payment(self, cfg):
        c = self.c
        w, obs = self.opener(cfg.start, cfg.cap)
        key = (w.tobytes(), cfg.task)
        if key not in self.forecast:
            self.forecast[key] = c.odds(cfg.task, w, obs, self.models.get(cfg.task))
        prob = self.forecast[key]
        active = c.buy(w, prob, cfg.cap, cfg.premium, self.blocks, cfg.solver)
        paid = np.full_like(self.full, np.nan)
        paid[active] = self.full[active]
        first = c.front[c.r, w]
        second = np.sum(c.full * active, axis=1)
        reopen = active[c.r, c.first] & (w > 0)
        debt = c.full[c.r, c.first] * reopen
        match = self.champion & (obs[:, :2] == self.ends).all(axis=1)
        full = active[c.r, self.reference]
        supporting = active[c.r, c.first] | (w > 0)
        resident = full | (match & (supporting | ~active.any(1)))
        seen = full | match
        new = full & ~match
        assert np.all(resident <= seen)
        stats = dict(
            first=first.mean(),
            second=second.mean(),
            tokens=(first + second).mean(),
            calls=(w > 0).mean() + active.sum(1).mean(),
            skipped=((w == 0) & ~active.any(1)).mean(),
            returning=reopen.mean(),
            extra=debt.mean(),
            revised=(new & reopen & self.champion).mean(),
            initial=match.mean(),
            fresh=new.mean(),
            seen=seen.mean(),
            eligible=resident.mean(),
            dif_hard=resident[self.s.hard].mean(),
        )
        return Payment(w, obs, paid, active, match, stats)

    def scores(self, cfg, pay, rules):
        c = self.c
        candidates = c.choose(pay.w, pay.reply, pay.mask, pay.paid, rules)
        for (z, u, a), (pick, w) in zip(rules, candidates, strict=True):
            v = replace(cfg, z=z, u=u, adjust=a)
            end = self.metrics(pick, w)
            agreement = (pick == self.reference) & ((w == 4) | pay.copied)
            result = np.array([end[k] for k in ("f1", "hit", "hard", "late")])
            delta = result - self.level
            if agreement.mean() > pay.stats["eligible"] + 1e-8:
                raise ArithmeticError("Reported unavailable answer")
            yield dict(
                name=v.name,
                **asdict(v),
                **pay.stats,
                **end,
                match=agreement.mean(),
                utility=result[0] + 0.25 * result[1],
                balanced=0.6 * result[0] + 0.2 * (result[2] + result[3]),
                worst=delta.min(),
                average=delta[:2].min(),
            )


def run(stage):
    a = Study("check")
    if stage == "screen":
        configs = list(price_grid())
        rules = ((1.5, 0.0, 0.0),)
    elif stage == "report":
        configs = shortlist(pd.read_csv(RESULTS / "recovery_screen.csv"))
        rules = WEIGHTS
    elif stage == "smoke":
        configs = [
            Recipe("tuple-80", "need", k, 7, 128)
            for k in ("core", "once", "direct", "round", "bare")
        ]
        rules = WEIGHTS
    else:
        raise ValueError("use smoke, screen or report")
    print("start", len(configs), len(rules), a.full_row, flush=True)
    records = []
    t = time.perf_counter()
    for i, cfg in enumerate(configs):
        paid = a.payment(cfg)
        records.extend(a.scores(cfg, paid, rules))
        if (i + 1) % max(50, len(configs) // 40) == 0:
            print(
                stage, i + 1, len(records), cfg.name, round(time.perf_counter() - t, 1), flush=True
            )
    if stage == "smoke":
        print(records[0])
    else:
        write("recovery_" + stage, records)


if __name__ == "__main__":
    run(sys.argv[1])
