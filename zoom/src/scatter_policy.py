"""Allocate within a group of live arrivals. The ledger supplies only paid responses."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import expit

from .race_review import NAMES
from .reading_budget import log_wait
from .role_grade import PRIMARY
from .scatter import ORDER, PATIENCE, prices, solo
from .scatter_fit import (
    KINDS,
    Distribution,
    all_points,
    cheap,
    correction,
    estimate,
    initial,
    probabilities,
)

WIDTHS = (8, 24, 48, 64, 96, 128, 256, 512)
ALLOWANCE = (24, 64, 96)
BLOCK = 32
BASE = ("prefix", "cheap", "rank", "score", "prior", "uncertainty", "solo")
POWER = (0, 0.5, 1)
FITTED = tuple(
    (source, basis, power)
    for source, basis, power in product(
        ("score", "prior", "uncertainty", "solo"), ("raw", "density"), POWER
    )
    if (basis, power) != ("raw", 1)
)
PRICE_RULE = {f"{s}_{k}_{int(2 * p)}": (s, k, p) for s, k, p in FITTED}
BASIC = (*BASE, *PRICE_RULE)
COUPLED = ("local", "integral", "update", "local_update", "broken")
DECISIONS = (*BASE, *COUPLED, "selected")
CHARGES = (0.5, 0.75, 1.0, 1.25)
GAINS = (0.5, 0.75, 1.0)


@dataclass(frozen=True)
class Rule:
    kind: str
    method: str
    gain: float
    fee: float

    def __post_init__(self):
        if (
            self.kind not in KINDS
            or self.method not in NAMES
            or self.gain not in GAINS
            or self.fee not in CHARGES
        ):
            raise ValueError("Check calibration")

    @classmethod
    def from_row(cls, row):
        return cls(row["kind"], row["method"], float(row["gain"]), float(row["fee"]))

    def menu(self, scores, words):
        if scores.shape != words.shape or not np.isfinite(scores).all():
            raise ValueError("Check pre-price scores")
        return scores - self.fee * log_wait(words, 1024)


def pick(entries):
    expected = {Rule(*x) for x in product(KINDS, NAMES, GAINS, CHARGES)}
    actual = {Rule.from_row(t) for t in entries}
    if (
        expected != actual
        or len(actual) != len(entries)
        or not np.isfinite([t["reward"] for t in entries]).all()
    ):
        raise ValueError("Incomplete decision panel")
    return [
        min(
            (r for r in entries if r["kind"] == k),
            key=lambda r: (-r["reward"], r["gain"], r["fee"], r["method"]),
        )
        for k in KINDS
    ]


def choose(entries):
    present = {(e["method"], int(e["depth"])) for e in entries}
    if (
        present != set(product(BASIC, ALLOWANCE))
        or len(present) != len(entries)
        or not np.isfinite([(e["reward"], e["tokens"]) for e in entries]).all()
    ):
        raise ValueError("Incomplete priority menu")
    return [
        min(
            (t for t in entries if int(t["depth"]) == d),
            key=lambda t: (-t["reward"], t["tokens"], t["method"]),
        )
        for d in ALLOWANCE
    ]


def prefix(s, depth):
    if depth not in WIDTHS:
        raise ValueError("Unknown group allowance")
    index = np.argsort(-s, axis=1, kind="stable")[:, :depth]
    out = np.zeros_like(s, bool)
    out[np.arange(len(s))[:, None], index] = True
    return out


def begin(data, price, ledger):
    paid = initial(data[PRIMARY])
    answers = ledger.pay(paid)
    x = cheap(data, price, paid, answers)
    return x, paid, answers


def forecast(x, paid, answers, models, rule, s):
    if rule.kind != "bins":
        raise ValueError("Require discrete outcomes")
    trained, readers = models
    mass = probabilities(trained, x)
    change = all_points(readers["bins"], x, paid, answers, rule.method)
    return Distribution.from_scores(s, mass, change, rule.gain)


def continuous(x, mask, answers, reader, rule, s):
    if rule.kind != "continuous" or mask.dtype != bool or answers.shape != (mask.sum(),):
        raise ValueError("Check continuous panel")
    delta = correction(reader, x[mask], answers, rule.method)
    output = s.astype("d", copy=True)
    output[mask] = estimate(s[mask], delta, rule.gain)
    return output


def simple(method, s, w, price, dist):
    if method not in BASIC or method == "prefix":
        raise ValueError("Check inspection rule")
    if method == "cheap":
        return -price.astype("d")
    if method == "rank":
        rank = np.argsort(np.argsort(-s, kind="stable", axis=1), kind="stable", axis=1)
        return -rank + 0.5 * expit(s.astype("d"))
    source, basis, power = PRICE_RULE.get(method, (method, "raw", 1))
    if source == "score":
        v = expit(s.astype("d"))
    elif source == "prior":
        v = dist.mean
    elif source == "uncertainty":
        v = (dist.rho * np.abs(dist.paid - dist.mean[:, :, None])).sum(2)
    elif source == "solo":
        v = solo(dist, w)
    else:
        raise ValueError("Unsupported priority")
    if basis == "density":
        v = v / np.expm1(np.minimum(w / PATIENCE, 1.0))
    return v / np.power(price.astype("d"), power)


def buy(priority, eligible, price, budget):
    if (
        priority.shape != eligible.shape
        or eligible.dtype != bool
        or price.shape != eligible.shape
        or price.dtype.kind not in "ui"
        or np.any(price <= 0)
        or not np.isfinite(priority).all()
        or int(budget) != budget
        or budget < 0
    ):
        raise ValueError("Check terms")
    which = np.flatnonzero(eligible)
    index = which[np.argsort(-priority.ravel()[which], kind="stable")]
    bill = price.ravel()[index]
    out = np.zeros_like(price, bool, order="C")
    if not len(bill):
        return out
    paid = np.cumsum(bill, dtype="i8")
    n = np.searchsorted(paid, budget, side="right")
    out.ravel()[index[:n]] = True
    left = budget - (int(paid[n - 1]) if n else 0)
    if n < len(bill) and left >= bill[n:].min():
        for j in np.flatnonzero(bill[n:] <= left) + n:
            if bill[j] <= left:
                out.ravel()[index[j]] = True
                left -= int(bill[j])
    if left < 0 or int(price[out].sum()) + left != budget or (price[eligible & ~out] <= left).any():
        raise ArithmeticError("Purchase not maximal")
    return out


def displaced(values, optional):
    out = np.zeros_like(values)
    for row, raw, eligible in zip(out, values, optional, strict=True):
        row[eligible] = np.roll(raw[eligible], int(eligible.sum()) // 2)
    return out


def allocate(method, depth, s, w, price, dist, ledger):
    """The maximum is enforced independently on this group. No borrowing between groups."""
    fixed, responses = ledger.record()
    if not np.array_equal(fixed, initial(s)):
        raise ValueError("Initial reviews not supplied")
    ref = prefix(s, depth)
    budget = int(price[ref].sum())
    if method == "prefix":
        if (ref & ~fixed).any():
            ledger.pay(ref & ~fixed)
        return budget
    if depth not in ALLOWANCE or len(s) > BLOCK or method not in (*BASIC, *COUPLED):
        raise ValueError("Check request group")
    first = budget - int(price[fixed].sum())
    if method in BASIC:
        rank = simple(method, s, w, price, dist)
    rounds = 2 if method in ("update", "local_update") else 1
    for stage in range(rounds):
        opened, observed = ledger.record()
        limit = budget - int(price[opened].sum())
        if rounds == 2 and stage == 0:
            limit = first // 2
        eligible = (~opened) & (w <= PATIENCE)
        if method in COUPLED:
            current = dist.revise(opened, observed)
            order = 0 if method.startswith("local") else ORDER
            value = prices(w, current, dist, opened, order)
            rank = value / price
            if method == "broken":
                rank = displaced(rank, eligible)
        paid = buy(rank, eligible, price, limit)
        if paid.any():
            ledger.pay(paid)
    if int(price[ledger.record()[0]].sum()) > budget:
        raise ArithmeticError("Overspend")
    return budget
