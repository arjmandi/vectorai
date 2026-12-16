"""Independent verification and replay of adaptive tests for nested reading sets."""

from dataclasses import dataclass

import numpy as np

from .native import extension

METHODS = ("all", "fixed", "adaptive", "cheap", "reduction", "uniform")
ARMS = len(METHODS)
DEPTH = (8, 16, 32)
MARGIN = {"exact": (0, 0, 0), "tight": (0, 1, 2), "main": (1, 2, 4), "wide": (2, 4, 8)}
PRICE = np.array([1.0, 0.5, 0.25])
STATES = np.arange(8, dtype="u1")
BIT = np.array([0, 1, 2, 4], dtype="u1")
POWERS = (1 << STATES).astype("u1")
SAME = (STATES[:, None, None] & STATES[None, None, :]) == (
    STATES[None, :, None] & STATES[None, None, :]
)
COMPAT = np.sum(SAME * POWERS[None, :, None], axis=1).astype("u1")


def build(given, mass, cost, slack):
    """No observation values enter the scheduler."""
    if any(
        v.dtype.kind not in "ui" or np.any(v < 0) or np.any(v > 100000)
        for v in (given, cost, np.asarray(slack))
    ):
        raise ValueError("Check discrete coordinates")
    return extension("carry").plan(
        np.ascontiguousarray(given, "i"),
        np.ascontiguousarray(mass, float),
        np.ascontiguousarray(cost, "i"),
        np.ascontiguousarray(slack, "i"),
    )


def incidence(given):
    """Address to eight-bit membership, using the order in each reference branch."""
    n = len(given)
    out = np.zeros((n, 512), "u1")
    if (
        given.shape != (n, 8, 32)
        or np.any((given < 0) | (given >= 512))
        or np.any(np.diff(np.sort(given, axis=2), axis=2) == 0)
    ):
        raise ValueError("Invalid reference order")
    start = 0
    for end in DEPTH:
        for i in range(8):
            out[np.arange(n)[:, None], given[:, i, start:end]] |= POWERS[i]
        yield out.copy()
        start = end


@dataclass
class Policy:
    known: np.ndarray
    shown: np.ndarray
    bills: np.ndarray
    expected: np.ndarray
    cost: np.ndarray
    forecast: np.ndarray


def verify(given, mass, cost, slack, routes, audit):
    """Check all transcripts, including unreachable-in-practice masks.

    At each action verify that the choice is constant over every full assignment
    still compatible with the visible answers. Zero terminates actions at a level.
    """
    n = len(given)
    if (
        routes.shape != (n, ARMS, 8, 3, 3)
        or routes.dtype != np.uint8
        or np.any(routes > 3)
        or audit.shape != (n, 5)
        or not np.isfinite(audit).all()
        or np.any(audit < 0)
        or np.any(audit[:, [1, 4]] > 495)
        or mass.shape != (n, 8)
        or cost.shape != (n, 3)
    ):
        raise ValueError("Invalid decision transcript")
    observed = np.zeros((n, ARMS, 8), "u1")
    history = np.zeros((*observed.shape, 3), "u1")
    shown = np.zeros(history.shape, "i")
    bills = np.zeros(history.shape, "i")
    paid = np.pad(cost, ((0, 0), (1, 0)))
    view = np.zeros((*observed.shape, 512), bool)
    for t, bank in enumerate(incidence(given)):
        stop = np.zeros_like(observed, bool)
        for j in range(3):
            action = routes[:, :, :, t, j]
            tests = BIT[action]
            possible = COMPAT[STATES, observed]
            divergent = action[:, :, :, None] != action[:, :, None, :]
            if np.any((stop & (action != 0)) | ((observed & tests) != 0)):
                raise ArithmeticError("Duplicate or postponed observation")
            if np.any(divergent & ((possible[:, :, :, None] & POWERS) != 0)):
                raise ArithmeticError("Used an answer before purchase")
            stop |= action == 0
            observed |= tests
            bills[:, :, :, t] += paid[np.arange(n)[:, None, None], action]
        history[:, :, :, t] = observed
        reveal = COMPAT[STATES, observed]
        at = bank[:, None, None, :]
        view |= (reveal[..., None] & at) != 0
        count = view.sum(-1)
        if (
            np.any(count > DEPTH[t] + slack[t])
            or np.any(count < DEPTH[t])
            or np.any(~view & ((at & POWERS[None, None, :, None]) != 0))
        ):
            raise ArithmeticError("Dropped a required passage or exceeded the display allowance")
        shown[:, :, :, t] = count
    if not np.all(history[:, 0] == 7) or np.any(history[:, 1] != history[:, 1, :1, :]):
        raise ArithmeticError("Invalid full or fixed policy")
    expected = bills @ PRICE
    forecast = np.einsum("nmq,nq->nm", expected, mass)
    i = METHODS.index("adaptive")
    if (
        np.max(np.abs(forecast[:, i] - audit[:, 0])) > 1e-8
        or np.max(np.abs(expected[:, 5].mean(1) - audit[:, 2])) > 1e-8
        or np.any(audit[:, 3] > forecast[:, i] + 1e-8)
        or np.any(forecast[:, i] > forecast.min(1) + 1e-8)
    ):
        raise ArithmeticError("Optimization disagrees with exhausted transcripts")
    return Policy(history, shown, bills, expected, np.cumsum(bills, axis=3), forecast)


def observed_view(given, mask, known):
    """Render the union using *only* the bits observed by the chosen policy."""
    n = len(given)
    if (
        mask.shape != (n,)
        or mask.dtype.kind not in "ui"
        or np.any((mask < 0) | (mask >= 8))
        or known.shape != (n, 3)
        or known.dtype.kind not in "ui"
        or np.any((known < 0) | (known >= 8))
        or np.any((known[:, :-1] & known[:, 1:]) != known[:, :-1])
    ):
        raise ValueError("Invalid sequence of observations")
    view = np.zeros((n, 512), bool)
    for i, bank in enumerate(incidence(given)):
        compatible = COMPAT[mask & known[:, i], known[:, i]]
        required = (bank & POWERS[mask, None]) != 0
        view |= (bank & compatible[:, None]) != 0
        if np.any(~view & required):
            raise ArithmeticError("Missing selected reference")
        yield view.copy()


def evaluate(views, flags, required, cost):
    data = []
    last = np.zeros(flags.shape, bool)
    for v in views:
        if np.any(last & ~v):
            raise ArithmeticError("Previously displayed source has been lost")
        hits = np.bitwise_count(np.bitwise_or.reduce(flags, axis=1, where=v))
        if np.any(hits > required):
            raise ValueError("Check source map")
        data.append(
            np.column_stack(
                [
                    v.sum(1),
                    np.sum(cost, axis=1, where=v),
                    hits == required,
                    hits / required,
                    hits > 0,
                ]
            )
        )
        last = v
    return np.stack(data, axis=1)


def compare_order(order, counts):
    if (
        counts.shape != (len(order), 3)
        or np.any(counts <= 0)
        or np.any(counts > order.shape[1])
        or np.any(np.diff(counts, axis=1) < 0)
    ):
        raise ValueError("Invalid list lengths")
    for j in range(3):
        v = np.zeros((len(order), 512), bool)
        v[np.arange(len(order))[:, None], order] = (
            np.arange(order.shape[1])[None, :] < counts[:, j, None]
        )
        yield v
