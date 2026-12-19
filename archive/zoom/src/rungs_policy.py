"""Separate acquisition from observations and check masked, serial and parallel orders."""

from dataclasses import dataclass

import numpy as np

from .rungs import BUDGETS, INDEX, METHODS, allowance, blocks, parallel, serial, waves_bound

MAIN = 512
SENSITIVITY = (1, 32, 128, 1959)


def keys():
    return [
        (size, f, policy)
        for size in (MAIN, *SENSITIVITY)
        for f in BUDGETS
        for policy in METHODS
        if size == MAIN or (f == 500 and policy == "index")
    ]


def key(size, f, policy):
    return f"{policy}_{size}_{f}"


def groups(rank, size):
    if size < 1:
        raise ValueError("Check batch size")
    for start in range(0, len(rank), size):
        yield rank[start : start + size]


def priorities(method):
    if method not in METHODS:
        raise ValueError("Check rule")
    return (
        method if method in ("mean", "myopic", "error", "doubt", "jump") else "index",
        method if method in ("error", "doubt") else "index",
    )


def dispatch(method, h, c, cap, read, prior):
    if method in INDEX:
        return parallel(h, c, cap, read, positive=method != "signed")
    if method == "fill":
        return serial(h, c, cap, read, positive=False, skip=True)
    return blocks(h, c, cap, read, method, prior=prior)


def audited(method, h, c, cap, b, prior):
    calls = []

    def reveal(ids):
        calls.extend(ids)
        return b[ids]

    obs = dispatch(method, h, c, cap, reveal, prior)
    paid = obs.stages > 0
    expected = paid & (method != "jump")
    if not np.array_equal(np.sort(np.asarray(calls, int)), np.nonzero(expected)[0]):
        raise ArithmeticError("Uncharged or repeated advance")
    poison = np.where(expected, b, np.nan)
    other = dispatch(method, h, c, cap, poison.__getitem__, prior)
    if (
        other.order != obs.order
        or not np.array_equal(other.stages, obs.stages)
        or other.rounds != obs.rounds
    ):
        raise ArithmeticError("Unrevealed information changed a purchase")
    if method in INDEX:
        single = serial(h, c, cap, poison.__getitem__, positive=method != "signed")
        if obs.order != single.order or not np.array_equal(single.stages, obs.stages):
            raise ArithmeticError("Different opening order under parallel purchase")
    return obs, int((~expected).sum())


@dataclass(frozen=True)
class Queue:
    rank: np.ndarray
    c: np.ndarray
    entry: dict
    second: dict
    prior: tuple

    def decide(self, size, f, policy):
        if not np.array_equal(np.sort(self.rank), np.arange(len(self.c))):
            raise ValueError("Input must visit every request once")
        stage = np.full(len(self.c), -1, np.int8)
        rows = []
        main, last = priorities(policy)
        for index, ids in enumerate(groups(self.rank, size)):
            c = self.c[ids]
            cap = allowance(c, f)
            trial, hidden = audited(
                policy,
                self.entry[main][ids],
                c,
                cap,
                self.second[last][ids],
                tuple(k[ids] for k in self.prior),
            )
            stage[ids] = trial.stages
            early = trial.stages > 0
            bound = waves_bound(c, c[early].sum()) if policy in INDEX else -1
            rows.append(
                dict(
                    method=policy,
                    size=size,
                    budget=f,
                    batch=index,
                    n=len(ids),
                    units=c.sum(),
                    extra=cap,
                    paid=trial.spent,
                    unused=cap - trial.spent,
                    entered=early.sum(),
                    deepest=(trial.stages == 2).sum(),
                    waves=len(trial.rounds),
                    first=trial.rounds[0] if trial.rounds else 0,
                    bound=bound,
                    checked=int(policy in INDEX),
                    hidden=hidden,
                )
            )
        if (stage < 0).any():
            raise ArithmeticError("Incomplete decision")
        return stage, rows
