"""The worst error a single first-hit cutoff could incur in a complete group."""

from fractions import Fraction
from itertools import groupby
from math import floor

import numpy as np

from .velocity_risk import Tail, errors


class Counts:
    """Activity and error trees. External indices are zero-based."""

    def __init__(self, n):
        if type(n) is not int or n < 1:
            raise ValueError("Check number of requests")
        self.n = n
        self.active = [0] * (n + 1)
        self.wrong = [0] * (n + 1)
        self.rows = [None] * n

    def change(self, idx, missed):
        if not 0 <= idx < self.n:
            raise IndexError("Unknown request")
        prior = self.rows[idx]
        self.rows[idx] = int(bool(missed))
        delta = self.rows[idx] - (prior or 0)
        fresh = int(prior is None)
        i = idx + 1
        while i <= self.n:
            self.active[i] += fresh
            self.wrong[i] += delta
            i += i & -i

    def count(self, limit):
        """Error on the first limit active requests, including all of them if fewer."""
        if type(limit) is not int or not 0 <= limit <= self.n:
            raise ValueError("Check the exit cap")
        power = 1 << (self.n.bit_length() - 1)
        idx = value = 0
        while power:
            nxt = idx + power
            if nxt <= self.n and self.active[nxt] <= limit:
                limit -= self.active[nxt]
                value += self.wrong[nxt]
                idx = nxt
            power >>= 1
        return value


def envelope(score, proposed, truth, cap=None):
    """Emit the multiset of scores whose upper tail equals the maximum reachable error."""
    a = np.asarray(score, float)
    state, y = np.asarray(proposed), np.asarray(truth)
    per_request = errors(a, state, y)  # checks the shapes and finiteness
    n, m = a.shape
    if cap is None:
        cap = n
    if type(cap) is not int or not 0 <= cap <= n:
        raise ValueError("Check group cap")
    events = []
    for i, row in enumerate(a):
        top = -np.inf
        for j, v in enumerate(row):
            if v > top:
                events.append((float(v), i, j))
                top = v
    counts, earliest = Counts(n), [m] * n
    witness = []
    for x, group in groupby(sorted(events, reverse=True), key=lambda v: v[0]):
        for _, i, j in group:
            if j >= earliest[i]:
                raise ArithmeticError("Non-record proposal")
            earliest[i] = j
            counts.change(i, state[i, j] != y[i])
        total = counts.count(cap)
        if total > len(witness):
            witness.extend([x] * (total - len(witness)))
    z = np.full(n, -np.inf)
    z[: len(witness)] = witness
    if len(witness) > cap or np.any(z > np.sort(per_request)[::-1]):
        raise ArithmeticError("Cost exceeds the individual upper bound")
    return z


def cap_for(n, count, risk):
    if type(n) is not int or n < 1 or type(count) is not int or count < 1:
        raise ValueError("Check group lengths")
    alpha = Fraction(str(risk))
    if not 0 < alpha < 1:
        raise ValueError("Check risk")
    return min(n, floor((count + 1) * alpha * n))


def charges(score, selected, truth, risks, count):
    """All new envelopes with only one sweep per distinct cap."""
    n = len(score)
    raw = errors(score, selected, truth)
    caps = {alpha: cap_for(n, count, alpha) for alpha in risks}
    actual = {k: envelope(score, selected, truth, k) for k in {n, *caps.values()}}
    for risk, cap in caps.items():
        yield risk, {"any": raw, "first": actual[n], "prefix": actual[cap]}


def at_risk(completed, risks):
    """Each element is a pair of finished Offers and terminal letters."""
    if not completed or not risks or len(set(risks)) != len(risks):
        raise ValueError("Need distinct risks and complete stories")
    tables = {k: {a: [] for a in risks} for k in ("any", "first", "prefix")}
    for seq, truth in completed:
        for alpha, items in charges(seq.scores, seq.selected, truth, risks, len(completed)):
            for kind, v in items.items():
                tables[kind][alpha].append(v)
    return {k: {a: Tail.from_stories(rows, a) for a, rows in v.items()} for k, v in tables.items()}


def crossing(scores, minimum, limit):
    """A fixed-cutoff replay. Used to verify the real decisions, never to make them."""
    a = np.asarray(scores, float)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all() or not np.isfinite(minimum):
        raise ValueError("Missing or invalid offers")
    n, d = a.shape
    if type(limit) is not int or not 0 <= limit <= n:
        raise ValueError("Bad limit")
    hit = a >= minimum
    return np.where(hit.any(1) & (hit.any(1).cumsum() <= limit), hit.argmax(1), d)


def verify(scores, at):
    a = np.asarray(scores, float)
    v = np.asarray(at)
    if a.ndim != 2 or not a.size or v.shape != (len(a),) or v.dtype.kind not in "iu":
        raise ValueError("Invalid stop times")
    if v.min() < 0 or v.max() > a.shape[1] or not np.isfinite(a).all():
        raise ValueError("Stops outside the panel or missing confidence")
    chosen = np.flatnonzero(v < a.shape[1])
    if not len(chosen):
        return
    low = float(a[chosen, v[chosen]].min())
    if not np.array_equal(crossing(scores, low, len(chosen)), v):
        raise ArithmeticError("An affordable first crossing was skipped")
