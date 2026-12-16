"""Conditional prices for checking a quotation, with or without a compulsory first read."""

from dataclasses import dataclass

import numpy as np

from .allowance import choose
from .outside_data import KINDS, STAGES, WIDTHS
from .recovery import ATTENTION, Context, norm, stack

# 2^15 * 8 * (1 + 2 * 31) fits the integer solver, even for incoherent forecasts.
SCALE = 2**15
TASKS = ("need", "path", "label", "blind")
ROUTES = ("paired", "free", "last", "score")
ROWS = np.arange(129)
SUBSETS = np.column_stack(
    [ROWS > 0, (np.maximum(ROWS[:, None] - 1, 0) >> np.arange(7)) & 1]
).astype("i")


@dataclass(frozen=True)
class Probe:
    kind: str
    width: int
    depth: int

    def __post_init__(self):
        if (
            self.width not in WIDTHS
            or self.depth not in STAGES
            or self.kind not in (*KINDS, "original")
            or (self.kind == "original" and self.depth != 12)
        ):
            raise ValueError("Check opening reader")


@dataclass(frozen=True)
class Plan:
    probe: Probe
    task: str
    route: str
    cap: int
    premium: int = 0
    share: int = 100

    def __post_init__(self):
        if (
            self.task not in TASKS
            or self.route not in ROUTES
            or not isinstance(self.cap, (int, np.integer))
            or self.cap <= 0
            or self.premium not in ATTENTION
            or not isinstance(self.share, (int, np.integer))
            or not 0 <= self.share <= 100
            or (self.route != "last" and self.share != 100)
        ):
            raise ValueError("Check controller settings")

    @property
    def name(self):
        p = self.probe
        return f"{p.kind}_{p.width}_{p.depth}_{self.task}_{self.route}_{self.cap}_{self.premium}_{self.share}"


def scores(prior, full):
    if full.shape != (*prior.shape, 5) or not np.isfinite(full).all():
        raise ValueError("Check full replies")
    return prior + 1.5 * norm(full)


def classes(first, same, best, rival):
    """0 unchanged, 1 corrected at first, 2 observed rival, 3 unseen. -1 denotes no rival."""
    first, same, best, rival = np.broadcast_arrays(first, same, best, rival)
    if np.any((first == rival) | (best < 0) | (first < 0) | (rival < -1)):
        raise ValueError("Invalid pair")
    return np.where(first == best, np.where(same, 0, 1), np.where(best == rival, 2, 3))


def resolution(law, own, other, weighted=False):
    """Return whether to switch without another read, then the expected gain of buying it."""
    law = np.asarray(law, float)
    if (
        law.ndim != 2
        or law.shape[1] != 4
        or (law.min() < 0 or np.max(np.abs(law.sum(1) - 1)) > 2e-6 or not np.isfinite(law).all())
    ):
        raise ValueError("Invalid forecast distribution")
    w, d, r, _ = law.T
    own, other, w = np.broadcast_arrays(own, other, w)
    if (
        w.shape != (len(law),)
        or np.any(own < 0)
        or np.any(other < 0)
        or not np.isfinite(own + other).all()
    ):
        raise ValueError("Check nonnegative prices")
    switch = other * r > own * w if weighted else r > w
    value = own * d + np.where(switch, own * w, other * r)
    return switch, value


def orders(value, cost, cap, first=None, mode="core"):
    """Maximize rounded gains. If supplied, first is required in every nonempty purchase."""
    v = np.asarray(value, float)
    c = np.asarray(cost)
    if (
        c.shape != v.shape
        or c.ndim != 2
        or c.shape[1] != 8
        or not len(c)
        or c.dtype.kind not in "iu"
        or c.min() < 1
        or c.max() > 384
        or not np.isfinite(v).all()
        or v.min() < 0
        or v.max() > 63.00001
        or not isinstance(cap, (int, np.integer))
        or cap < 0
    ):
        raise ValueError("Check purchase inputs")
    v = np.rint(v * SCALE).astype("i")
    if first is None:
        ids = np.flatnonzero(v)
        ans = np.zeros(c.shape, bool)
        if len(ids) and cap:
            z = np.zeros(len(ids), "i")
            ans.flat[ids] = choose(
                stack_int(z, v.flat[ids]), stack_int(z, c.flat[ids]), cap, mode
            ).actions
    else:
        first = np.asarray(first)
        i = np.arange(len(c))
        if (
            first.shape != i.shape
            or first.dtype.kind not in "iu"
            or first.min() < 0
            or first.max() > 7
        ):
            raise ValueError("Invalid required passage")
        j = np.broadcast_to(np.arange(8), c.shape).copy()
        j[i, first] = 0
        j[:, 0] = first
        u = v[i[:, None], j] @ SUBSETS.T
        p = c[i[:, None], j] @ SUBSETS.T
        idx = choose(u, p, cap, mode).actions
        ans = np.zeros(c.shape, bool)
        ans[i[:, None], j] = SUBSETS[idx]
        if (ans.any(1) & ~ans[i, first]).any():
            raise ArithmeticError("Missing comparison")
    if c[ans].sum() > cap:
        raise ArithmeticError("Exceeded order budget")
    return ans


def stack_int(a, b):
    return np.column_stack([a, b]).astype("i")


class Screen:
    """Visible information after opening one source. No storage for any rival's replies."""

    def __init__(self, c: Context, probe: Probe, short):
        self.c, self.probe = c, probe
        # First two columns are always CHARACTER coordinates, including in the short reader.
        self.short = y = np.asarray(short)
        if (
            y.shape != (c.n, 17)
            or not np.isfinite(y).all()
            or (
                (y[:, 0] < 0).any()
                or (y[:, 0] >= y[:, 1]).any()
                or not np.equal(y[:, :2], np.floor(y[:, :2])).all()
            )
        ):
            raise ValueError("Invalid first observation")
        a = c.a
        i, j = c.r, c.first
        self.opening = opening_cost(c, probe)
        self.complete = c.full
        self.width = self.opening - a["question"] - 3
        start = a["starts"][i, j]
        end = a["ends"][i, j]
        x, z = y[:, :2].T
        shared = np.maximum(0, np.minimum(z, end) - np.maximum(x, start))
        coverage = self.opening / c.full[i, j]
        self.shape = stack(
            [
                coverage,
                self.opening,
                self.width,
                probe.depth * np.ones(c.n),
                self.width < c.lead_length,
                np.log1p(c.lead_length - self.width),
            ]
        )
        self.reply = stack(
            [
                y[:, 2:],
                norm(y),
                z - x,
                start == x,
                end == z,
                shared / np.maximum(z - x, end - start),
                np.log1p(np.abs(x - start)),
                np.log1p(np.abs(z - end)),
                y[:, 5] + y[:, 6],
                y[:, 7:11].sum(1),
            ]
        )

    def pairs(self, i, j, blind=False):
        c = self.c
        h = c.first[i]
        p, q = c.a["prior"], c.raw_priority
        parts = [
            c.features[i, j],
            c.base[i],
            self.shape[i],
            h == j,
            p[i, j] - p[i, h],
            q[i, j] - q[i, h],
            c.a["initial"][i, j] == c.a["initial"][i, h],
            c.a["last"][i, j] == c.a["last"][i, h],
            c.rank[i, j],
            c.full[i, j],
        ]
        if not blind:
            parts.extend([self.reply[i], norm(self.short)[i] * 1.5 + p[i, h] - p[i, j]])
        return stack(parts)

    def inputs(self, blind=False):
        c = self.c
        return self.pairs(np.repeat(c.r, 8), np.tile(np.arange(8), c.n), blind)

    def challenge(self, i, j, seen):
        c = self.c
        if (
            seen.shape != (len(i), 5)
            or i.shape != j.shape
            or i.ndim != 1
            or (j == c.first[i]).any()
            or not np.isfinite(seen).all()
        ):
            raise ValueError("Check rival observation")
        p = c.a["prior"]
        start, end = c.a["starts"][i, j], c.a["ends"][i, j]
        peak = p[i, j] + 1.5 * norm(seen)
        diff = peak - (p[i, c.first[i]] + 1.5 * norm(self.short[i]))
        return stack(
            [
                self.pairs(i, j),
                seen[:, 2:],
                norm(seen),
                peak,
                diff,
                seen[:, 1] - seen[:, 0],
                start == seen[:, 0],
                end == seen[:, 1],
                np.log1p(np.abs(start - seen[:, 0])),
                np.log1p(np.abs(end - seen[:, 1])),
            ]
        )


def opening_cost(c, probe):
    n = c.a["question"]
    if n.shape != (c.n,) or n.dtype.kind not in "iu" or n.min() < 1 or n.max() >= 381:
        raise ValueError("Check question length")
    return np.minimum(n + 3 + np.minimum(c.lead_length, probe.width), 384).astype("i")
