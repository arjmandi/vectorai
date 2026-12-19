"""Pay to inspect a quotation only while its estimated answer benefit exceeds cost."""

from dataclasses import dataclass

import numpy as np

from .beacon import full_fees, locate, observation, require
from .beacon_field import POWERS, PRICES, SIZE
from .fusion import Decision
from .lantern import CELL, PARTITION, check_p
from .native import extension
from .opportunity import signal
from .rank_forecast import opening
from .trail import verify_trace

PREMIUMS = ((0, 0), (0, 2), (0, 32), (2, 2), (2, 8), (2, 32), (8, 8), (8, 32))
READOUTS = ("utility", "plain", "fixed")
# Price, final rule, observation resolution, prior.
FAMILIES = {
    "two": ("two", "utility", 15, "fit"),
    "one": ("one", "utility", 15, "fit"),
    "short": ("short", "utility", 15, "fit"),
    "mid": ("mid", "utility", 15, "fit"),
    "upper": ("upper", "utility", 15, "fit"),
    "permanent": ("permanent", "utility", 15, "fit"),
    "force": ("force", "utility", 15, "fit"),
    "plain": ("two", "plain", 15, "fit"),
    "fixed": ("two", "fixed", 15, "fit"),
    "binary": ("two", "utility", 2, "fit"),
    "bands": ("two", "utility", 5, "fit"),
    "tree": ("two", "utility", 15, "tree"),
    "inside": ("two", "utility", 15, "inside"),
}
GROUPS = tuple(dict.fromkeys((m, p, price == "one") for price, _, m, p in FAMILIES.values()))
UPPER = ("mid", "upper", "permanent")


@dataclass(frozen=True)
class Quote:
    price: np.ndarray
    order: np.ndarray
    gap: np.ndarray
    probes: np.ndarray


@dataclass(frozen=True)
class Forecast:
    base: np.ndarray
    pay: np.ndarray
    null: np.ndarray
    delta: np.ndarray
    revise: np.ndarray
    weight: np.ndarray

    @property
    def states(self):
        return self.pay.shape[-1]

    def quote(self, remaining, density, paid, index, level=3):
        require(
            remaining.dtype == np.uint8 and index.dtype.kind in "iu" and type(level) is int,
            "Unexpected address or precision",
        )
        return Quote(
            *extension("verdict").quote(
                self.base, self.null, self.pay, self.delta, remaining, density, paid, index, level
            )
        )


def forecast(y, law, late, hard, resolution=15, prior="fit", alternative=None):
    """Combine likelihoods and reward moments before dividing by the reference probability."""
    require(
        (late, hard) in PREMIUMS
        and resolution in (2, 5, 15)
        and prior in ("fit", "tree", "inside"),
        "Unspecified model",
    )
    p = law.prior
    total = p.sum(1, keepdims=True)
    require(
        p.shape == y["prior"].shape and (p > 0).all() and (total <= 1 + 1e-12).all(),
        "Wrong source distribution",
    )
    if prior == "inside":
        p = p / total
    elif prior == "tree":
        require(alternative is not None and alternative.shape == p.shape, "Missing source estimate")
        p = total * check_p(alternative, 8)
    weight = 1.0 + late * (np.arange(8) >= 3) + hard * (np.argsort(opening(y), axis=1) >= 3)

    def combine(r):
        v = r[:, :, -1, :]
        return v if resolution == 15 else v @ PARTITION[resolution]

    hit, null, old, new = map(combine, (law.positive, law.null, law.original, law.revised))
    require(
        (null > 0).all() and np.max(np.abs(old.sum(2) - law.cheap)) < 1e-10,
        "Unreachable or inconsistent reply",
    )
    check_p(hit, resolution)
    check_p(null, resolution)
    delta = p[:, :, None] * (hit / null - 1.0)
    gross = (np.maximum(old, new) + 0.25 * hit) / null
    return Forecast(
        p * weight * (law.cheap + 0.25),
        (p * weight)[:, :, None] * gross,
        np.ascontiguousarray(null),
        delta,
        new > old,
        weight,
    )


def threshold(prices, key):
    require(key in FAMILIES and FAMILIES[key][0] == key, "Unknown price")
    if key == "mid":
        return 0.5 * (prices[..., 1] + prices[..., 2])
    return prices[
        ...,
        0 if key in ("one", "short") else 2 if key == "upper" else 3 if key == "permanent" else 1,
    ]


def depth(prices, key, fees=PRICES):
    """Counterfactual depths on a fully disclosed path. Only for tuning or retrospective checks."""
    require(
        prices.ndim == 3
        and prices.shape[1:] == (8, 4)
        and len(fees) > 0
        and np.isfinite(fees).all()
        and min(fees) >= 0,
        "Invalid price grid",
    )
    values = threshold(prices, key).copy()
    require(np.isfinite(values).all() and np.min(values) >= 0, "Missing quote")
    if key == "force":
        values[:, 0] = np.inf
    return (
        np.minimum.accumulate(values, axis=1)[None, :, :] > np.asarray(fees)[:, None, None]
    ).sum(2)


@dataclass(frozen=True)
class Journey:
    action: Decision
    answer: np.ndarray
    price: np.ndarray
    order: np.ndarray
    gap: np.ndarray
    probes: np.ndarray

    def choice(self, rule="utility"):
        size = SIZE[self.action.mask]
        return self.answer[np.arange(len(size)), size, READOUTS.index(rule)]


def play(y, model, call, key="two", fee=0.0, count=None, rank=None, audit=False):
    """One callback per nonempty round. Predetermined counts can also use an adaptive order."""
    y = observation(y)
    n = len(model.base)
    require(
        key in FAMILIES
        and FAMILIES[key][0] == key
        and np.isfinite(fee)
        and fee >= 0
        and model.base.shape == y["prior"].shape,
        "Bad policy",
    )
    require(count is None or (type(count) is int and 0 <= count <= 8), "Invalid fixed depth")
    if rank is not None:
        require(
            count is not None
            and rank.shape == (n, 8)
            and rank.dtype.kind in "iu"
            and np.all(np.sort(rank, axis=1) == np.arange(8)),
            "Invalid fixed order",
        )
    level = 3 if key in UPPER or audit else 1 if key == "one" else 2
    mask = np.zeros(n, np.uint8)
    billed = np.zeros(n)
    trace = np.zeros(n, np.uint32)
    answers = np.full((n, 9, 3), 255, np.uint8)
    prices = np.full((n, 8, 4), np.nan)
    orders = np.full((n, 8, 2), 8, np.uint8)
    gaps = np.zeros((n, 8))
    probes = np.zeros((n, 8), np.uint8)
    best = np.zeros(n)
    z = np.ones(n)
    value = model.base.copy()
    revised = np.zeros((n, 8), np.uint8)
    score = np.full((n, 8), -np.inf)
    invoices = full_fees(y)
    answers[:, 0, 2] = 2 * locate(y)
    active = np.arange(n)

    for k in range(9):
        for j, utility in enumerate((value[active], value[active] / model.weight[active])):
            chosen = utility.argmax(1)
            answers[active, k, j] = 2 * chosen + revised[active, chosen]
        if k:
            answers[active, k, 2] = 2 * score[active].argmax(1) + 1
        if k == 8 or k == count:
            break
        if rank is not None:
            i = active
            site = rank[i, k]
        else:
            t = model.quote(~mask, z, best, active, level)
            prices[active, k] = t.price
            orders[active, k] = t.order
            gaps[active, k] = t.gap
            probes[active, k] = t.probes
            buy = (
                np.ones(len(active), bool)
                if count is not None or (not k and key == "force")
                else (threshold(t.price, key) > fee)
            )
            i = active[buy]
            site = t.order[buy, 0 if key == "one" else 1].astype(int)
        if not len(i):
            break
        require(not np.any(mask[i] & POWERS[site]), "Repeated purchase")
        mask[i] |= POWERS[site].astype(np.uint8)
        trace[i] |= (site.astype(np.uint32) + 1) << (4 * k)
        reply = call(i, site)
        require(
            reply.shape == (len(i), 7)
            and np.isfinite(reply).all()
            and np.array_equal(reply[:, 6], invoices[i, site]),
            "Invalid reply or invoice",
        )
        cheap = np.column_stack((y["starts"][i, site], y["ends"][i, site]))
        mark = CELL[model.states][signal(cheap, reply)]
        paid = model.pay[i, site, mark]
        value[i, site] = paid
        revised[i, site] = model.revise[i, site, mark]
        score[i, site] = y["prior"][i, site].astype(float) + 1.5 * (
            reply[:, 2].astype(float) - 0.5 * reply[:, 3].astype(float)
        )
        billed[i] += reply[:, 6]
        best[i] = np.maximum(best[i], paid)
        z[i] += model.delta[i, site, mark]
        active = i
    verify_trace(trace, mask)
    result = Journey(Decision(mask, trace, billed), answers, prices, orders, gaps, probes)
    for rule in READOUTS:
        code = result.choice(rule)
        require(
            np.max(code) < 16 and np.all((code % 2 == 0) | ((mask & POWERS[code // 2]) > 0)),
            "Unpurchased reply selected",
        )
    return result
