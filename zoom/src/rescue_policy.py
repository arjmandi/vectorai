"""Separate use of a locator for searching, updating and returning a quotation."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import logit

from .beacon import require
from .overtake import BONUS, FEES, PRICES, Policy, Reader, strength
from .tilt import weights
from .verdict_policy import Answer

TIMES = (0.75, 0.0, 1.0)
MODES = ("trade", "gain")
TAGS = ("buffer", "guard", "point", "cap")
ESTIMATES = tuple((a, b, c) for a in TIMES for b in (0.0, 0.75, 1.0) for c in (1, 0))
FAMILIES = tuple((r, *s) for r in MODES for s in ESTIMATES)


def label(r, a, b, c, tag):
    return f"lift_{r}_{int(4 * a)}_{int(4 * b)}_{c}_{tag}"


NAMES = tuple(label(*t, g) for t in FAMILIES for g in TAGS)
PRIMARY = NAMES[0]
CAP = NAMES[3]
MATCH = tuple(label("paired", *t, "same") for t in ESTIMATES)
ORDER = (*NAMES, *MATCH)


@dataclass(frozen=True)
class Rule(Policy):
    before: float
    after_time: float
    vote: int

    def checked(self):
        super().checked()
        require(
            self.view == "field"
            and self.reason == "shortfall"
            and self.rule in MODES
            and (self.before, self.after_time, self.vote) in ESTIMATES,
            "Unknown evidence schedule",
        )
        return self


def rule_for(row):
    return Rule(**{k: row[k] for k in Rule.__dataclass_fields__}).checked()


def plan(rows):
    out = {}
    for k, row in zip(NAMES, rows, strict=True):
        t = rule_for(row)
        require(
            k == row["name"] == label(t.rule, t.before, t.after_time, t.vote, row["tag"])
            and row["fallback"] == int(not row["met"])
            and row["price"] == PRICES[t.step]
            and row["opening"] == FEES[t.start]
            and row["bonus"] == BONUS[t.tilt]
            and (not row["fallback"] or t.tilt == 0),
            "Altered selection",
        )
        out[k] = (t, 8 if row["fallback"] else None)
    a = next(out[s][0] for s in NAMES[:4] if out[s][1] is None)
    for k, (b, d, v) in zip(MATCH, ESTIMATES, strict=True):
        out[k] = (replace(a, before=b, after_time=d, vote=v).checked(), None)
    require(tuple(out) == ORDER, "Missing choice")
    return out


def added(prob):
    require(((0 < prob) & (prob < 1)).all(), "Invalid second opinion")
    return 1.5 * logit(prob)


class Search(Reader):
    def run(self, rule, request, count=None):
        require(
            (rule.before, rule.after_time) == (self.x.before_time, self.x.time), "Wrong estimate"
        )
        if not rule.vote or count is not None:
            return super().run(rule, request, count)
        # Re-evaluate only received records. The correction never changes shopping.
        score = np.full((self.n, 8), -np.inf)
        bonus = BONUS[rule.tilt] * np.log(weights(self.locator, rule.u, rule.v))

        def receive(i, j):
            packet = request(i, j)
            score[i, j] = (
                self.prior[i, j]
                + 1.5 * strength(packet)
                + bonus[i, j]
                + added(self.x.weak.after(i, j, packet))
            )
            return packet

        initial = super().run(rule, receive)
        j = score.argmax(1)
        use = initial.act.mask != 0
        require(np.array_equal(np.isfinite(score.max(1)), use), "Unobserved vote")
        return Answer(initial.act, np.where(use, 2 * j + 1, initial.code).astype(np.uint8)).checked(
            self.y
        )


def winners(values, order):
    """Running maxima on the design-only path with ties resolved by retrieval rank."""
    n = len(order)
    i = np.arange(n)
    out = np.empty_like(order)
    best = np.full(n, -np.inf)
    where = np.full(n, 8)
    for depth, j in enumerate(order.T):
        z = values[i, j]
        take = (z > best) | ((z == best) & (j < where))
        where = np.where(take, j, where)
        best = np.maximum(z, best)
        out[:, depth] = where
    return out
