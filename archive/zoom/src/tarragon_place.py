"""Convert fine answer intensities into auditable nested displays."""

from dataclasses import dataclass

import numpy as np

from .anise import PLANNERS
from .caraway_scope import Scope
from .chervil_field import METHODS, PRIMARY
from .fennel import hull
from .guten import WIDTHS, check
from .native import extension

BETA = {"full": 1.0, "warm": 0.5}
SIMPLE = (
    "free",
    "crop",
    "plain_exact",
    "plain_contains",
    "order_exact",
    "order_contains",
    "plain_arithmetic",
    "plain_geometric",
    "order_arithmetic",
    "order_geometric",
)
MODES = {
    "unit": (1.0, 1.0, 1.0),
    "passage": (3.0, 1.0, 1.0),
    "exact": (1.0, 3.0, 1.0),
    "contains": (1.0, 1.0, 3.0),
    "tree": (1.0, 1.0, 1.0),
}
POOLS = ("crop", "one_unit", "solve_unit")
RULE = METHODS.index(PRIMARY)
FIELDS = (
    "total",
    "possible",
    "retained",
    "loss",
    "relative",
    "active",
    "events",
    "calls",
    "choice",
    "pinned",
    "sweeps",
    "gap",
)


@dataclass(frozen=True)
class Case:
    temp: str
    mode: str
    cap: int = 128
    pin: bool = True

    @property
    def name(self):
        return f"{self.temp}_{self.mode}_{self.cap}" + ("" if self.pin else "_nopin")

    @property
    def direct(self):
        return not self.mode.startswith("solve_")


def inventory():
    for key in BETA:
        for mode in SIMPLE:
            # At the two temperatures the forecasts on known proposals are identical.
            if key == "warm" and mode.endswith(("_exact", "_contains")):
                continue
            yield Case(key, mode)
        for tag in MODES:
            for form in ("one", "solve"):
                yield Case(key, form + "_" + tag)
        for cap in (24, 384):
            for mode in POOLS:
                yield Case(key, mode, cap)
    for mode in POOLS:
        yield Case("full", mode, pin=False)


CASES = tuple(inventory())
CASETAGS = tuple(c.name for c in CASES)
OPTIONS = tuple((c, planner) for c in CASES for planner in PLANNERS)
NAMES = tuple(c.name + "_" + planner for c, planner in OPTIONS)
TARGET = NAMES.index("full_solve_unit_128_joint")
KEEP = np.array([planner != "free" for c, planner in OPTIONS])
DIRECT = np.array([c.direct for c, planner in OPTIONS])
CANDIDATE = KEEP & ~DIRECT
PAIR = np.array(
    [NAMES.index(t.replace("_solve_", "_one_")) if "_solve_" in t else -1 for t in NAMES]
)


def all_scores(s):
    out = {}
    for temp, beta in BETA.items():
        for key, v in s.simple(beta):
            out[(temp, key)] = v, 0, 0.0
        for key, weights in MODES.items():
            f, prior, base = s.fit(beta, weights, key == "tree")
            out[(temp, "one_" + key)] = s.expand(f.one, prior, base), 1, 0.0
            out[(temp, "solve_" + key)] = s.expand(f.mass, prior, base), f.sweeps, f.gap
    return out


def center(e, raw):
    i, j = map(int, raw[RULE])
    if j >= 0:
        a, b = hull(e.unit[j])
    elif i >= 0:
        a, b = e.src[i, 1:3]
    else:
        return 0
    return min(len(e.w) - 1, int(a + max(a, b - 1)) // 2)


def pin(e, issued, guard):
    j = int(issued[RULE, 1])
    if j < 0:
        return []
    a, b = guard.close(*hull(e.unit[j]))
    return [(a, b)] if b - a <= WIDTHS[0] else []


def audit(z, ids, guard, locked):
    check(z.shape == (len(OPTIONS), 3, 3, 2))
    a, b = z[..., 0], z[..., 1]
    active = a >= 0
    check((a[~active] == -1).all() and (b[~active] == -1).all())
    check((a[active] < b[active]).all() and b.max() <= len(ids))
    check((~active[..., 1:] | (active[..., :-1] & (a[..., 1:] > b[..., :-1]))).all())
    words = (b - a).sum(2)
    check((words <= WIDTHS).all() and guard.valid[z].all())
    cuts = z[(z > 0) & (z < len(ids))]
    check((ids[cuts - 1] < ids[cuts]).all())
    earlier = (
        ((a[:, 1:, None, :] <= a[:, :-1, :, None]) & (b[:, 1:, None, :] >= b[:, :-1, :, None])).any(
            -1
        )
        | ~active[:, :-1]
    ).all(-1)
    check(earlier[KEEP].all())
    if locked:
        left, right = locked[0]
        granted = ((a <= left) & (b >= right)).any(-1)
        check(granted[np.array([c.pin for c, p in OPTIONS])].all())
    return dict(
        words=words,
        runs=active.sum(2),
        loss=np.column_stack([np.zeros(len(z)), ~earlier]),
        short=(active & (b - a <= 4)).sum(2),
        blank=words == 0,
    )


def place(e, s, raw, issued):
    guard = Scope.make(e.bits, "wide")
    nav = extension("anise").Navigator(np.flatnonzero(guard.valid).tolist())
    pool = extension("tarragon_pool").Pool(s.where, guard.left, guard.right)
    locked = pin(e, issued, guard)
    pos = center(e, raw)
    forecasts = all_scores(s)
    summary = []
    z = np.full((len(OPTIONS), 3, 3, 2), -1, "i")
    for j, c in enumerate(CASES):
        v, it, gap = forecasts[c.temp, c.mode]
        x, w, total, possible, retained, active = pool.reduce(v, c.cap)
        must = locked if c.pin else []
        check(
            0 <= retained <= possible + 1.0e-10 * (1 + total)
            and possible <= total + 1.0e-10 * (1 + total)
        )
        # Ties use unscaled weights. The unnormalized intensity is the objective.
        ans, values, index, calls = nav.solve(x, w, must, WIDTHS, (3, 3, 3), pos)
        value = np.asarray(values)
        check(
            np.isfinite(value).all()
            and (value >= 0).all()
            and value[3].sum() + 1.0e-9 >= value[[0, 2]].sum(1).max()
            and (value <= value[1] + 1.0e-9).all()
        )
        loss = max(0.0, possible - retained)
        summary.append(
            [
                total,
                possible,
                retained,
                loss,
                loss / possible if possible else 0.0,
                active,
                len(x),
                calls,
                index,
                len(must),
                it,
                gap,
            ]
        )
        for i, path in enumerate(ans):
            for t, intervals in enumerate(path):
                if intervals:
                    z[4 * j + i, t, : len(intervals)] = intervals
    audit(z, e.ids, guard, locked)
    return z, np.array(summary, "d")
