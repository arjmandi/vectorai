"""The observation model and sequential reader. No pre-evaluated unpurchased answers in play."""

from dataclasses import dataclass

import numpy as np

from .beacon import full_fees, require
from .beacon_field import POWERS, PRICES
from .fusion import Decision
from .nearby import VIEWS
from .rank_forecast import opening
from .tilt import FEES, GOALS, PREMIUMS, weights
from .trail import Access
from .verdict_policy import Answer

RULES = ("trade", "gain", "source", "time")
REASONS = ("shortfall", "repair")
BONUS = (0.0, 0.5, 1.0, 1.5, 2.0)
FAMILIES = tuple(
    (v, c, r)
    for v in reversed(VIEWS)
    for c in RULES
    for r in (REASONS if c in RULES[:2] else REASONS[:1])
)
NAMES = tuple("_".join((*family, tag)) for family in FAMILIES for tag in GOALS)
PRIMARY = NAMES[0]


@dataclass(frozen=True)
class Policy:
    view: str
    rule: str
    reason: str
    u: int
    v: int
    tilt: int
    start: int
    step: int

    def checked(self):
        require(
            self.view in VIEWS
            and self.rule in RULES
            and self.reason in REASONS
            and (self.u, self.v) in PREMIUMS
            and all(type(t) is int for t in (self.u, self.v, self.tilt, self.start, self.step))
            and 0 <= self.start < len(FEES)
            and 0 <= self.step < len(PRICES)
            and 0 <= self.tilt < len(BONUS),
            "Unknown displacement policy",
        )
        return self


def strength(observed):
    return observed[..., 2].astype(float) - 0.5 * observed[..., 3].astype(float)


def fit(raw, source):
    require(
        source.shape == raw.shape[:2]
        and raw.shape == (len(raw), 8, 7)
        and np.isin(source, [0, 1]).all()
        and (source.sum(1) <= 1).all()
        and np.isfinite(raw).all(),
        "Invalid empirical score data",
    )
    actual = source.astype(bool)
    x = strength(raw)
    require(actual.any() and (~actual).any(), "Missing score category")
    return np.sort(x[actual]), np.sort(x[~actual])


def chance(samples, base, bonus, mark, earlier):
    """How often the original comparison strictly favors this passage after tie breaking."""
    base, bonus, mark, earlier = np.broadcast_arrays(base, bonus, mark, earlier)
    pivot = (mark - bonus - base) / 1.5
    k = np.searchsorted(samples, pivot)
    n = len(samples)
    # Verify both sides against the actual arithmetic. An ulp in the offset can change a tie.
    left = base + 1.5 * samples[np.maximum(k - 1, 0)] + bonus
    right = base + 1.5 * samples[np.minimum(k, n - 1)] + bonus
    low = (k > 0) & ((left > mark) | ((left == mark) & earlier))
    high = (k < n) & ((right < mark) | ((right == mark) & ~earlier))
    fix = low | high
    if np.any(fix):
        a, b, h, t = (z[fix] for z in (base, bonus, mark, earlier))
        lo = np.zeros(len(a), int)
        hi = np.full(len(a), n)
        while (lo < hi).any():
            mid = (lo + hi) // 2
            alt = a + 1.5 * samples[np.minimum(mid, n - 1)] + b
            better = (alt > h) | ((alt == h) & t)
            lo = np.where((lo < hi) & ~better, mid + 1, lo)
            hi = np.where(better, mid, hi)
        k = np.array(k, copy=True)
        k[fix] = lo
    return (n - k) / n


class Reader:
    def __init__(self, x, law):
        self.x = x
        self.n = x.n
        self.y = x.y
        self.scores = law
        require(
            len(law) == 2
            and all(
                t.ndim == 1 and len(t) > 0 and np.isfinite(t).all() and (np.diff(t) >= 0).all()
                for t in law
            ),
            "Unordered score law",
        )
        values = x.values["source"]
        self.p = values / np.maximum(1.0, values.sum(1, keepdims=True))
        self.missing = np.maximum(0.0, 1.0 - self.p.sum(1))
        require((self.p > 0).all() and (self.p < 1).all() and (self.missing < 1).all(), "Bad prior")
        self.locator = opening(self.y)
        self.pointer = x.leader
        self.cost = full_fees(self.y)
        self.prior = self.y["prior"].astype(float)

    def start(self, w, reason):
        benefit = self.p * w
        benefit[np.arange(self.n), self.pointer] *= self.x.values[reason]
        return benefit.sum(1)

    def bids(self, rule, active, w, paid, clock, score, bonus):
        seen = paid > 0
        pending = self.p[active] * ~seen
        r = self.missing[active] + pending.cumsum(1)[:, -1]
        offer = pending * w[active]
        if rule == "time":
            offer *= (-np.expm1(-r * clock) / r)[:, None]
        else:
            if rule in ("trade", "gain"):
                best = score.argmax(1)
                row = np.arange(len(active))
                threshold = score[row, best, None]
                before = np.arange(8) < best[:, None]
                args = self.prior[active], bonus[active], threshold, before
                offer *= chance(self.scores[0], *args)
                if rule == "trade":
                    risk = w[active, best] * paid[row, best]
                    offer -= risk[:, None] * chance(self.scores[1], *args)
            offer /= (r + paid.cumsum(1)[:, -1])[:, None]
        require(np.isfinite(offer).all() and (~seen).any(1).all(), "Bad bid")
        return np.where(seen, -np.inf, offer)

    def run(self, rule, request, count=None):
        rule.checked()
        n = self.n
        require(count is None or (type(count) is int and 0 <= count <= 8), "Wrong fixed count")
        w = weights(self.locator, rule.u, rule.v)
        bonus = BONUS[rule.tilt] * np.log(w)
        mask = np.zeros(n, np.uint8)
        trace = np.zeros(n, np.uint32)
        bill = np.zeros(n, float)
        score = np.full((n, 8), -np.inf)
        if count is None:
            current = np.flatnonzero(self.start(w, rule.reason) > FEES[rule.start])
        else:
            current = np.arange(n)
        paid = np.zeros((n, 8))
        tau = np.full(n, np.inf)
        top = self.p * w
        for k in range(8 if count is None else count):
            if not len(current):
                break
            if count is not None or not k:
                j = top[current].argmax(1)
                top[current, j] = -np.inf
            else:
                v = self.bids(
                    rule.rule, current, w, paid[current], tau[current], score[current], bonus
                )
                keep = v.max(1) > PRICES[rule.step]
                current = current[keep]
                if not len(current):
                    break
                j = v[keep].argmax(1)
            packet = request(current, j)
            require(
                packet.shape == (len(j), 7)
                and np.isfinite(packet).all()
                and np.array_equal(packet[:, 6], self.cost[current, j])
                and np.all((mask[current] & POWERS[j]) == 0),
                "Invalid purchase",
            )
            mask[current] |= POWERS[j].astype(np.uint8)
            trace[current] |= (j.astype(np.uint32) + 1) << (4 * k)
            bill[current] += packet[:, 6]
            score[current, j] = self.prior[current, j] + 1.5 * strength(packet) + bonus[current, j]
            if count is None and k < 7:
                q = self.x.after(current, j, packet)
                not_here = 1 - self.p[current, j]
                paid[current, j] = not_here * q / (1 - q)
                tau[current] = np.minimum(tau[current], -np.log(q) / not_here)
        code = np.where(mask == 0, 2 * self.pointer, 2 * score.argmax(1) + 1).astype(np.uint8)
        return Answer(Decision(mask, trace, bill), code).checked(self.y)

    def replay(self, raw, rule, count=None):
        request = Access(raw)
        out = self.run(rule, request, count)
        request.match(out.act)
        return out
