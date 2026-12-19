"""A one-address opening followed by the unchanged trade rule, with lazy quotation requests."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .beacon import require
from .dividend import ADDRESSES, QUOTES, RULES, address, selective
from .overtake import BONUS, FEES, PRICES, Policy, Reader
from .rescue_policy import TAGS
from .trail import Access

FAMILIES = tuple(product(QUOTES, ADDRESSES, RULES))
OPENINGS = tuple(product(QUOTES, ADDRESSES))


def label(quote, site, objective, tag):
    return "_".join(("one", quote, site, objective, tag))


NAMES = tuple(label(*f, t) for f in FAMILIES for t in TAGS)
MATCH = tuple(label(*f, "same") for f in FAMILIES)
PRIMARY = NAMES[0]
ORDER = NAMES + MATCH
ZERO = tuple(f"one_{q}_{s}_0" for q, s in OPENINGS)
FREE = ZERO[:-1]


@dataclass(frozen=True)
class Schedule:
    quote: str
    site: str
    objective: str
    policy: Policy

    @classmethod
    def load(cls, r):
        row = Policy(
            "field", "trade", "shortfall", r["u"], r["v"], r["tilt"], r["start"], r["step"]
        ).checked()
        require(
            (r["quote"], r["site"], r["objective"]) in FAMILIES
            and r["opening"] == FEES[row.start]
            and r["price"] == PRICES[row.step]
            and r["bonus"] == BONUS[row.tilt],
            "Unregistered choice",
        )
        return cls(r["quote"], r["site"], r["objective"], row)


def plan(rows):
    out = {}
    for name, r in zip(NAMES, rows, strict=True):
        x = Schedule.load(r)
        require(
            name == r["name"] == label(x.quote, x.site, x.objective, r["tag"])
            and r["selected"] in TAGS
            and r["fallback"] == int(r["selected"] != r["tag"]),
            "Wrong quotation schedule",
        )
        out[name] = x
    for name, f in zip(MATCH, FAMILIES, strict=True):
        out[name] = Schedule(*f, out[PRIMARY].policy)
    require(tuple(out) == ORDER and len(set(out)) == len(out), "Incomplete schedules")
    return out


class Opening(Reader):
    def __init__(self, x, law, context, forecasts):
        super().__init__(x, law)
        require(self.y is context.y and set(forecasts) == set(QUOTES), "Changed context")
        self.context = context
        self.forecasts = forecasts
        self.bound = None
        self.observed = None

    def start(self, w, reason):
        require(reason == "shortfall" and self.bound is not None, "Missing price")
        fee = FEES[self.bound.policy.start]
        model = self.forecasts[self.bound.quote]

        def issue(i, j):
            packet = self.observed(i, j)
            features = self.context.inputs(i, j, packet)
            return model.predict(features, self.bound.objective)

        proposed, used = selective(self.p, w, self.pointer, fee, issue)
        require(
            np.array_equal(used, np.flatnonzero(self.observed.rank >= 0)), "Missing quote record"
        )
        return proposed

    def serve(self, schedule, request, quote):
        require(self.bound is None and (quote.rank < 0).all(), "Cannot reuse opening")
        self.bound = schedule
        self.pointer = address(self.p, self.x.leader, schedule.site)
        self.observed = quote
        try:
            ans = super().run(schedule.policy, request)
            quote.audit(self.pointer, ans.act.mask, ans.code)
            return ans
        finally:
            self.bound = None
            self.observed = None
            self.pointer = self.x.leader

    def replay_selected(self, schedule, raw, quote):
        request = Access(raw)
        ans = self.serve(schedule, request, quote)
        request.match(ans.act)
        return ans
