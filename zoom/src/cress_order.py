"""Reference-free ordering and pre-commitment choices for CRESS."""

from dataclasses import dataclass

import numpy as np

from .cress_access import Request
from .cress_kg import DIRECT, KERNELS, PRIMARY, Gaussian, correlation, program
from .guten import check

OBJECTIVES = ("answer", "low", "medium", "joint", "support")
RATIOS = (0, 0.10, 0.35, 1, None)
EXTRA = ("greedy", "variance", "plain", "prior", "mass", "density", "random")
ORDERS = KERNELS + EXTRA
LIMIT = 32
SEED = 103187
DECIMALS = 11
NAMES = tuple(f"{k}_{j}" for k in OBJECTIVES for j in ORDERS)


def mixture(key):
    w = RATIOS[OBJECTIVES.index(key)]
    v = np.array([0.0, 1.0]) if w is None else np.array([1.0, w]) / (1 + w)
    variance = (v[0] * 0.06) ** 2 + (v[1] * 0.03) ** 2
    return v, variance


def kernel(key):
    if key in KERNELS:
        return key
    check(key in EXTRA)
    return PRIMARY if key in ("greedy", "variance") else DIRECT


@dataclass(frozen=True)
class Context:
    q: Request
    graph: object
    mass: np.ndarray
    rand: np.ndarray
    tie: np.ndarray
    kernels: dict
    paths: np.ndarray

    @classmethod
    def make(cls, q, seed):
        n = len(q.inputs)
        g = program(q.edges)
        _, _, reachable = g.profile(np.zeros(len(q.groups)))
        mass = np.bincount(q.groups[(q.index + q.starts).ravel()], minlength=n)
        check(mass.sum() == q.index.size and mass.min() > 0 and q.inputs.min() > 0)
        legal = np.zeros(n, bool)
        legal[q.groups[np.isfinite(reachable)]] = True
        priority = np.argsort(-mass, kind="stable")
        return cls(
            q,
            g,
            mass,
            np.random.default_rng(seed).permutation(n),
            priority,
            {k: correlation(k, q.kernels, q.groups) for k in KERNELS},
            legal,
        )

    def highest(self, profile):
        out = np.full(len(self.mass), -np.inf)
        np.maximum.at(out, self.q.groups, profile)
        return out

    def choose(self, values, observed):
        ids = self.tie[~observed[self.tie]]
        return ids[np.round(values[ids], DECIMALS).argmax()]


@dataclass(frozen=True)
class Run:
    sequence: np.ndarray
    paths: np.ndarray
    gains: np.ndarray
    counters: tuple


def walk(ctx, objective, rule, read, mode="rank", limit=LIMIT):
    """Only 'read' can supply a posterior and it is invoked once per distinct purchase."""
    q = ctx.q
    n = min(limit, len(q.inputs))
    v, var = mixture(objective)
    kind = kernel(rule)
    state = Gaussian(q.prior @ v, ctx.kernels[kind] * var, q.groups, mode)
    paths = np.empty((n + 1, 3), "i2")
    gains = np.full(n, -1.0)
    seq = np.empty(n, "i2")
    probes = 0
    discrepancy = 0.0
    fixed = None
    gain = rule in KERNELS
    if rule == "mass":
        fixed = ctx.mass
    elif rule == "density":
        fixed = ctx.mass / q.inputs
    elif rule == "random":
        fixed = ctx.rand
    for step in range(n + 1):
        path, _, profile = ctx.graph.profile(state.estimate())
        paths[step] = path
        if step == n:
            break
        if gain:
            values, work = state.value(ctx.graph)
            probes += work
            gains[step] = values.max() / 3
        elif rule == "variance":
            values = np.where(ctx.paths, np.diag(state.cov), -np.inf)
        elif fixed is None:
            values = ctx.highest(profile)
            if rule == "prior":
                fixed = values
        else:
            values = fixed
        j = ctx.choose(values, state.observed)
        seq[step] = j
        obs = read(j)
        err = state.reveal(j, obs.post @ v)
        discrepancy = max(err, discrepancy)
    check(len(np.unique(seq)) == n and (paths >= 0).all() and (paths < len(q.groups)).all())
    check((gain and (gains >= 0).all()) or (not gain and (gains == -1).all()))
    return Run(seq, paths, gains, (probes, discrepancy))


def batch(ctx, archive, audit=False):
    n = min(LIMIT, len(ctx.mass))
    shape = (len(OBJECTIVES), len(ORDERS))
    choices = np.empty((*shape, n + 1, 3), "i2")
    seq = np.empty((*shape, n), "i2")
    gains = np.empty((*shape, n))
    meters = np.zeros((*shape, 4))
    checked = changed = 0
    error = 0.0
    for i, goal in enumerate(OBJECTIVES):
        for j, rule in enumerate(ORDERS):
            access = archive.account()
            job = walk(ctx, goal, rule, access.buy)
            check(np.array_equal(access.order, job.sequence))
            choices[i, j] = job.paths
            seq[i, j] = job.sequence
            gains[i, j] = job.gains
            meters[i, j] = (*job.counters, int(ctx.q.inputs[job.sequence].sum()), access.outputs)
            if audit:
                compare = walk(ctx, goal, rule, archive.account().buy, mode="closed")
                checked += 1
                if not (
                    np.array_equal(job.paths, compare.paths)
                    and np.array_equal(job.sequence, compare.sequence)
                ):
                    changed += 1
                else:
                    error = max(error, np.max(np.abs(job.gains - compare.gains), initial=0.0))
    check(np.all(choices[:, :, 0] == choices[:, 0:1, 0]))
    check(np.array_equal(seq[0, -3:], seq[-1, -3:]))
    return choices, seq, gains, meters, (checked, changed, error)
