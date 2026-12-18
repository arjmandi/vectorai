"""Commit predicted events after checking complete paths, without human labels."""

from dataclasses import dataclass

import numpy as np

from . import saffron
from .basil import close
from .caraway_scope import Scope
from .guten import WIDTHS, check
from .native import extension

TEMPS = ("full", "warm")
SCORES = ("crop", "plain_arithmetic", "plain_geometric", "one", "solve")
PRIORITIES = ("mass", "horizon", "width", "mass_cost", "horizon_cost", "width_cost")
CONDITIONS = ("all", "pointer", "wide", "cue")
MAIN = "warm_solve_all_256_horizon"
COUNTS = (
    "proposals",
    "locked",
    "cost",
    "additional",
    "visited",
    "alternatives",
    "stopped",
    "mass48",
    "mass112",
    "mass224",
)


@dataclass(frozen=True)
class Case:
    temp: str
    score: str
    condition: str
    cap: int
    order: int

    @property
    def name(self):
        return f"{self.temp}_{self.score}_{self.condition}_{self.cap}_{PRIORITIES[self.order]}"

    @property
    def safe(self):
        return self.condition == "all"


def designs():
    for guard in ("wide", "cue"):
        for temp in TEMPS:
            for score in SCORES:
                for cond in CONDITIONS:
                    if (cond == "cue") != (guard == "cue"):
                        continue
                    for cap in (24, 256, 768) if cond == "all" else (256,):
                        for j in range(6) if cap == 256 else (1,):
                            yield Case(temp, score, cond, cap, j)


CASES = tuple(designs())
NAMES = tuple(c.name for c in CASES)
MAIN_ID = NAMES.index(MAIN)
DIRECT = np.array([c.score != "solve" for c in CASES])
SAFE = np.array([c.safe for c in CASES])
PIN = np.array([c.condition in ("all", "pointer") for c in CASES])
WIDE = np.array([c.condition != "cue" for c in CASES])


def evidence(space):
    out = {}
    for temp, beta in zip(TEMPS, (1.0, 0.5), strict=True):
        for k, r in saffron.signals(space, beta):
            if k in SCORES:
                out[temp, k] = r
    check(set(out) == {(t, b) for t in TEMPS for b in SCORES})
    return out


class Events:
    def __init__(self, space, guard):
        self.pool = extension("tarragon_pool").Pool(space.where, guard.left, guard.right)
        self.splits = {}
        for i, v in enumerate(space.units):
            if len(v) > 1:
                parts = close(guard, v)
                if len(parts) > 1:
                    self.splits[int(space.addr[i])] = parts
        self.ids = list(self.splits)

    def offers(self, values, cap=768):
        # Contiguous and genuinely separated events cannot collide after closure.
        # The native routine merges and ranks the union before truncating.
        x = values.copy()
        x[self.ids] = 0.0
        ranges, weight, _, _, _, _ = self.pool.reduce(x, cap)
        units = [(a,) for a in ranges]
        units.extend(self.splits.values())
        weight.extend(values[self.ids].tolist())
        return units, weight


def promises(e, old, issued, guard):
    units = e.ids.searchsorted(e.cs[:, :2])
    pin = saffron.components(e, issued)
    out = {"wide": ((), (), ()), "cue": ((), (), ())}
    sets = []
    points = []
    for z in old:
        p = saffron.promised(z, pin)
        points.append(close(guard, p))
        sets.append(close(guard, p + saffron.promised(z, units)))
    out["all"] = tuple(sets)
    out["pointer"] = tuple(points)
    return out


def place(e, space, old, issued):
    wide = Scope.make(e.bits, "wide")
    cue = Scope.make(e.bits, "cue")
    promised = promises(e, old, issued, wide)
    center = 0
    for z in old:
        if z[0, 0] >= 0:
            center = int((z[0, 0] + z[0, 1] - 1) // 2)
            break
    active = evidence(space)
    result = []
    records = []
    keys = []
    for guard in (wide, cue):
        build = extension("pepper").Build(np.flatnonzero(guard.valid).tolist(), WIDTHS)
        events = Events(space, guard)
        for temp in TEMPS:
            for score in SCORES:
                v = active[temp, score]
                items, mass = events.offers(v, 768 if guard is wide else 256)
                for cond in CONDITIONS:
                    if (cond == "cue") != (guard is cue):
                        continue
                    for cap in (24, 256, 768) if cond == "all" else (256,):
                        orders = list(range(6)) if cap == 256 else [1]
                        paths, counts, sums = build.menu(
                            promised[cond], items, mass, cap, center, orders
                        )
                        result.extend(paths)
                        keys.extend(Case(temp, score, cond, cap, j).name for j in orders)
                        records.append(np.column_stack([counts, np.asarray(sums).reshape(-1, 3)]))
    check(tuple(keys) == NAMES)
    values = np.concatenate(records)
    check(values.shape == (len(NAMES), len(COUNTS)))
    check((values[:, 0] == values[:, [1, 2, 3, 6]].sum(1)).all())
    check(np.all(np.diff(values[:, -3:], axis=-1) >= -1.0e-10))
    z = np.full((len(result), 3, 3, 2), -1, "i")
    for j, path in enumerate(result):
        for w, runs in enumerate(path):
            z[j, w, : len(runs)] = np.asarray(runs).reshape(-1, 2)
    check(saffron.nesting(z).all() and wide.valid[z[WIDE]].all() and cue.valid[z].all())
    check(((z[:, :, :, 1] - z[:, :, :, 0]).sum(2) <= WIDTHS).all())
    return z, values
