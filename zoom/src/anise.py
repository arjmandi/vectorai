"""Choose a nested path using the same evidence and costs as forward selection."""

from dataclasses import dataclass

import numpy as np

from .chervil_field import Law, geometry
from .fennel import EXTRA, FAMILY, LAWS, NAMES, Ledger, Policy, marginals
from .guten import WIDTHS, check
from .native import extension

SLOTS = {"three": (3, 3, 3), "grow": (3, 4, 6), "six": (6, 6, 6)}
PLANNERS = ("forward", "free", "back", "joint")


@dataclass(frozen=True)
class Case:
    limits: str
    law: str
    task: str

    @property
    def policy(self):
        return Policy(self.law, self.task, True)

    @property
    def name(self):
        return self.limits + "_" + self.law + "_" + self.task

    @property
    def candidate(self):
        return self.law in FAMILY and self.policy.guard == "wide"

    @property
    def control(self):
        return self.policy.control


def cases():
    for step in SLOTS:
        for law in LAWS:
            tasks = ["mixed"]
            if step == "three" and law in EXTRA:
                tasks += ["literal", "halo", "cue"]
            for task in tasks:
                yield Case(step, law, task)


CASES = tuple(cases())
OPTIONS = tuple((c, planner) for c in CASES for planner in PLANNERS)
POLICY = tuple(c.name + "_" + v for c, v in OPTIONS)
POSITION = np.array([NAMES.index(c.policy.name) for c, v in OPTIONS], "i")
KEEP = np.array([v != "free" for c, v in OPTIONS])
CAP = np.array([SLOTS[c.limits] for c, v in OPTIONS])
NARROW = np.array([c.task == "cue" for c, v in OPTIONS])
START = "three_average_half_mixed"
FROZEN = POLICY.index(START + "_joint")


def pack(decisions):
    data = np.full((len(decisions), 3, 6, 2), -1, "i")
    for j, path in enumerate(decisions):
        for i, u in enumerate(path):
            if u:
                data[j, i, : len(u)] = u
    return data


def properties(data, wide, cue, ids):
    check(data.shape == (len(OPTIONS), 3, 6, 2))
    a, b = data[..., 0], data[..., 1]
    active = a >= 0
    check((a[~active] == -1).all() and (b[~active] == -1).all())
    check((a[active] < b[active]).all() and b.max() <= len(ids))
    check((~active[..., 1:] | (active[..., :-1] & (a[..., 1:] > b[..., :-1]))).all())
    words = (b - a).sum(2)
    runs = active.sum(2)
    check((words <= WIDTHS).all() and (runs <= CAP).all())
    cuts = data[(data > 0) & (data < len(ids))]
    check(
        (ids[cuts] > ids[cuts - 1]).all()
        and cue.valid[data].all()
        and wide.valid[data[~NARROW]].all()
    )
    retained = (
        ((a[:, 1:, None, :] <= a[:, :-1, :, None]) & (b[:, 1:, None, :] >= b[:, :-1, :, None])).any(
            -1
        )
        | ~active[:, :-1]
    ).all(-1)
    check(retained[KEEP].all())
    return dict(
        words=words,
        runs=runs,
        gaps=np.maximum(0, runs - 1),
        singles=(b - a == 1).sum(-1),
        small=(active & (b - a <= 4)).sum(-1),
        blank=words == 0,
        loss=np.column_stack([np.zeros(len(words)), ~retained]),
        new_gaps=np.column_stack([np.zeros(len(words)), np.maximum(0, np.diff(runs, axis=1))]),
        cue_break=np.zeros_like(words),
        wide_break=~wide.valid[data].all(axis=(-1, -2)),
    )


def screens(e, raw, issued, previous):
    lib = extension("anise")
    layout = geometry(e)
    pages = {kind: Ledger(e, kind, layout[1][:-3]) for kind in ("wide", "cue")}
    nav = {k: lib.Navigator(p.valid.tolist()) for k, p in pages.items()}
    models = {}
    masses = {}
    objectives = {}
    chosen = []
    info = []
    numerical = []
    for c in CASES:
        rule = c.policy
        j = rule.index
        k = rule.guard
        page = pages[k]
        family, mode = c.law.split("_")
        if family not in models:
            models[family] = Law.make(e, family, layout)
        if c.law not in masses:
            masses[c.law] = marginals(models[family], mode)
        tag = (c.law, c.task)
        if tag not in objectives:
            objectives[tag] = page.money(c.task, masses[c.law])
        loc = page.center(raw[j])
        pin = page.pin(issued[j])
        answer, utility, ix, calls = nav[k].solve(
            *objectives[tag], pin, WIDTHS, SLOTS[c.limits], loc
        )
        if pin:
            a, b = pin[0]
            check(all(any(u <= a and b <= v for u, v in row) for p in answer for row in p))
        chosen.extend(answer)
        info.append((ix, calls))
        numerical.extend(utility)
    data = pack(chosen)
    values = np.asarray(numerical, "d").reshape(-1, 4, 3)
    check(
        np.isfinite(values).all()
        and (values >= 0).all()
        and (values[:, 3].sum(1) >= values[:, [0, 2]].sum(2).max(1) - 1.0e-9).all()
        and (values <= values[:, 1:2] + 1.0e-9).all()
    )
    for i, c in enumerate(CASES):
        if c.limits == "three":
            r = NAMES.index(c.policy.name)
            check(np.array_equal(data[i * 4 : i * 4 + 2, :, :3], previous[r : r + 2]), c.name)
    observed = properties(data, pages["wide"].scope, pages["cue"].scope, e.ids)
    nested = observed["loss"][1::4].sum(1) == 0
    return data, values, np.column_stack([info, nested]).astype("i")
