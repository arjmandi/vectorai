"""Separate the price of leaving the proposed source from the decision after search."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import logit

from .beacon import full_fees, require
from .beacon_field import POWERS
from .dividend import separate
from .dividend_policy import Opening, Schedule
from .fusion import Decision
from .overtake import FEES, PREMIUMS, Policy, strength
from .tilt import weights
from .trail import Access
from .verdict_policy import Answer

# name -> (weight on the log rank premium, weight on the second log odds, informed)
VOTES = {
    "joint": (3, 3, False),
    "original": (2, 0, False),
    "rich": (3, 3, True),
    "half": (3, 1.5, False),
    "no_vote": (3, 0, False),
    "earlier_rank": (2, 3, False),
    "no_rank": (0, 3, False),
    "high_rank": (4, 3, False),
}
EXTRA = tuple(k for k in VOTES if k != "original")


@dataclass(frozen=True)
class Plan:
    eta: float = 0.03
    start: int = 34
    vote: str = "joint"
    step: int = 35

    def schedule(self):
        require(
            self.vote in VOTES and np.isfinite(self.eta) and 0 <= self.eta <= 1,
            "Unknown terminal rule or opportunity weight",
        )
        policy = Policy("field", "trade", "shortfall", 2, 8, 4, self.start, self.step).checked()
        return Schedule("equilibrium", "probability", "hybrid", policy)


FACTORIAL = {
    f"accord_{mass}_{fee}_{choice}": Plan(eta, fee, choice)
    for (mass, eta), fee, choice in product(
        (("small", 0.03), ("full", 1.0)), (34, 35), ("joint", "original")
    )
}
PLANS = {
    **FACTORIAL,
    **{f"accord_vote_{k}": Plan(vote=k) for k in EXTRA[1:]},
    **{f"accord_fee_{k}": Plan(start=k) for k in (33, 36)},
    **{f"accord_price_{k}": Plan(step=k) for k in (34, 36)},
    **{f"accord_factor_{k}": Plan(eta=k / 100) for k in (0, 1, 10, 30)},
}
NAMES = tuple(PLANS)
PRIMARY = NAMES[0]
CONTROL = "accord_full_35_original"
FIXED = {
    f"accord_at_{u}_{v}_{t}_{k}": (u, v, t, k)
    for (u, v), t, k in product(PREMIUMS, EXTRA, range(1, 9))
}
CURRENT = NAMES + tuple(FIXED)


def odds(x):
    require(np.ndim(x) == 1 and np.all((0 < x) & (x < 1)), "Unusable posterior")
    return logit(x)


def score(unweighted, log_weight, vote, forecasts):
    beta, alpha, informed = VOTES[vote]
    out = unweighted + beta * log_weight
    if alpha:
        out = out + alpha * forecasts[informed]
    require(out.shape == log_weight.shape and np.isfinite(out).all(), "Bad voting shape or score")
    return out


class Client(Opening):
    def __init__(self, base, plan):
        super().__init__(base.x, base.scores, base.context, base.forecasts)
        self.plan = plan
        self.rule = plan.schedule()
        self.w = weights(self.locator, self.rule.policy.u, self.rule.policy.v)
        require(
            np.array_equal(self.p, base.p) and self.x.time == 1, "Changed observations or update"
        )

    def start(self, w, reason):
        require(
            self.bound == self.rule and reason == "shortfall" and np.array_equal(w, self.w),
            "Wrong opening",
        )
        away, here = separate(self.p, w, self.pointer)
        value = self.plan.eta * away
        i = np.flatnonzero(value <= FEES[self.plan.start])
        if len(i):
            j = self.pointer[i]
            packet = self.observed(i, j)
            x = self.context.inputs(i, j, packet)
            gain = self.forecasts[self.rule.quote].predict(x, self.rule.objective)
            require(gain.shape == i.shape and np.all((0 <= gain) & (gain <= 1)), "Bad forecast")
            value[i] += here[i] * gain
        require(np.array_equal(i, np.flatnonzero(self.observed.rank >= 0)), "Unrecorded proposal")
        return value

    def decide(self, request, quote):
        marks = np.full((self.n, 8), -np.inf)
        vote = self.plan.vote
        _, alpha, rich = VOTES[vote]
        forecast = self.x.rich if rich else self.x.weak

        def receive(i, j):
            packet = request(i, j)
            inputs = {rich: odds(forecast.after(i, j, packet))} if alpha else {}
            marks[i, j] = score(
                self.prior[i, j] + 1.5 * strength(packet), np.log(self.w[i, j]), vote, inputs
            )
            return packet

        old = self.serve(self.rule, receive, quote)
        use = old.act.mask != 0
        require(
            np.array_equal(np.isfinite(marks), (old.act.mask[:, None] & POWERS) > 0),
            "Votes on unobserved evidence",
        )
        code = np.where(use, 2 * marks.argmax(1) + 1, old.code).astype(np.uint8)
        if vote == "original":
            require(np.array_equal(code, old.code), "Changed original decision")
        return Answer(old.act, code).checked(self.y)

    def simulate(self, raw, quote):
        request = Access(raw)
        answer = self.decide(request, quote)
        request.match(answer.act)
        return answer


def fixed(base, u, v, request):
    """Emit every fixed-depth winner before any later observation has been requested."""
    n = base.n
    i = np.arange(n)
    w = weights(base.locator, u, v)
    order = np.argsort(-base.p * w, axis=1, kind="stable")
    fee = full_fees(base.y)
    top = np.full((len(EXTRA), n), -np.inf)
    winner = np.full((len(EXTRA), n), 8)
    mask = np.zeros(n, np.uint8)
    trace = np.zeros(n, np.uint32)
    billed = np.zeros(n)
    for depth, j in enumerate(order.T, 1):
        packet = request(i, j)
        require(
            packet.shape == (n, 7)
            and np.isfinite(packet).all()
            and np.array_equal(packet[:, 6], fee[i, j]),
            "Invalid fixed purchase",
        )
        billed += packet[:, 6]
        mask |= POWERS[j].astype(np.uint8)
        trace |= (j.astype(np.uint32) + 1) << (4 * (depth - 1))
        inputs = {
            False: odds(base.x.weak.after(i, j, packet)),
            True: odds(base.x.rich.after(i, j, packet)),
        }
        original = base.prior[i, j] + 1.5 * strength(packet)
        log_w = np.log(w[i, j])
        values = np.stack([score(original, log_w, t, inputs) for t in EXTRA])
        take = (values > top) | ((values == top) & (j < winner))
        winner = np.where(take, j, winner)
        top = np.maximum(top, values)
        act = Decision(mask.copy(), trace.copy(), billed.copy())
        request.match(act)
        for t, key in enumerate(EXTRA):
            answer = Answer(act, (2 * winner[t] + 1).astype(np.uint8)).checked(base.y)
            yield f"accord_at_{u}_{v}_{key}_{depth}", answer
