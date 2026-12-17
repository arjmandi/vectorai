"""Price observable actions and choose answers with no access to unpurchased replies."""

from dataclasses import dataclass

import numpy as np

from . import accord, capacity
from .beacon import require
from .beacon_field import POWERS, SIZE
from .conduit_input import Quote
from .dividend import One
from .dividend_policy import Opening
from .fusion import Decision
from .overtake import BONUS, Reader, strength
from .release import execute
from .rescue import Mixed
from .rescue_policy import PRIMARY as VOTE
from .rescue_policy import Search
from .squadshifts_rules import NO_PROPOSAL
from .tilt import weights
from .verdict_policy import Answer

SCHEDULES = {"queue": "geometric", "bound": "bound", "length": "length"}
INDEPENDENT = {"independent": NO_PROPOSAL, "vote": VOTE}
FIELD = (*SCHEDULES, *INDEPENDENT, "selective", "one", "mixture")
ALL = (*FIELD, "earlier", "eight")
AGAIN = ("queue", "bound", "independent", "selective")
FIXED = (
    "word_fixed_field_2_32_2_2",
    "accord_at_2_8_high_rank_2",
    "accord_at_2_32_rich_3",
    "capacity_at_2_8_thirteen_3",
    "capacity_at_2_8_locator_2",
)
BEST = "word_fixed_field_0_0_0_1"
DEPTH = np.array([2, 2, 3, 3, 2], int)
SEED = 871315


def order(panel):
    require(panel in ("pilot", "part1", "part2", "part3"), "Unknown panel")
    index = 0 if panel == "pilot" else int(panel[-1])
    rng = np.random.default_rng(178537 + index)
    result = [str(x) for x in rng.permutation(ALL)]
    return result + [x for x in result[::-1] if x in AGAIN]


def assignment(n, shares, seed):
    require(
        tuple(shares) == FIXED
        and np.all(np.array(list(shares.values())) > 0)
        and abs(sum(shares.values()) - 1) < 1e-12
        and n > 0,
        "Different fixed mixture",
    )
    u = np.random.default_rng(seed).random(n)
    return np.searchsorted(np.cumsum(list(shares.values()))[:-1], u, side="right")


def fees(rows):
    x = np.sort(np.asarray(rows, int))
    start = np.arange(0, len(x), 32)
    stop = np.minimum(start + 32, len(x))
    return len(start), int((((x[stop - 1] + 7) // 8) * 8 * (stop - start)).sum())


class Purchases:
    def __init__(self, n, callback):
        self.callback = callback
        self.raw = np.full((n, 8, 7), np.nan)
        self.trace = np.zeros(n, np.uint32)
        self.mask = np.zeros(n, np.uint8)
        self.total = np.zeros(n, np.int64)
        self.rounds = []

    def buy(self, i, j):
        n = len(i)
        require(
            i.shape == j.shape == (n,)
            and n > 0
            and i.dtype.kind in "iu"
            and j.dtype.kind in "iu"
            and i.min() >= 0
            and i.max() < len(self.raw)
            and j.min() >= 0
            and j.max() < 8
            and not (self.mask[i] & POWERS[j]).any()
            and (i[1:] >= i[:-1]).all()
            and len(np.unique(i.astype(np.int64) * 8 + j.astype(np.int64))) == n,
            "Duplicate, missing or unpriced address",
        )
        t = self.callback(i, j)
        require(
            t.shape == (n, 7)
            and np.isfinite(t).all()
            and (t[:, 0] < t[:, 1]).all()
            and (t[:, 6] > 0).all()
            and (t[:, 6] <= 384).all()
            and (t[:, 0] >= 0).all()
            and np.array_equal(t[:, :2], t[:, :2].astype(int))
            and np.array_equal(t[:, 6], t[:, 6].astype(int)),
            "Invalid payment",
        )
        self.raw[i, j] = t
        if np.all(i[1:] > i[:-1]):
            size = SIZE[self.mask[i]].astype(np.uint32)
            self.trace[i] |= (j.astype(np.uint32) + 1) << (4 * size)
            self.mask[i] |= POWERS[j].astype(np.uint8)
            self.total[i] += t[:, 6].astype(np.int64)
        else:
            edge = np.r_[True, i[1:] != i[:-1]]
            local = np.arange(n) - np.maximum.accumulate(np.where(edge, np.arange(n), 0))
            size = SIZE[self.mask[i]].astype(np.uint32) + local.astype(np.uint32)
            np.bitwise_or.at(self.trace, i, (j.astype(np.uint32) + 1) << (4 * size))
            np.bitwise_or.at(self.mask, i, POWERS[j].astype(np.uint8))
            np.add.at(self.total, i, t[:, 6].astype(np.int64))
        f = t[:, 6].astype(int)
        batches, padded = fees(f)
        self.rounds.append(
            dict(
                step=len(self.rounds) + 1,
                count=n,
                tokens=int(f.sum()),
                batches=batches,
                padded=padded,
            )
        )
        return t

    def charged(self):
        return Decision(self.mask.copy(), self.trace.copy(), self.total.copy())

    def audit(self, act):
        require(
            np.array_equal(self.mask, act.mask)
            and np.array_equal(self.trace, act.trace)
            and np.array_equal(self.total, act.billed)
            and np.array_equal(np.isfinite(self.raw).all(2), (self.mask[:, None] & POWERS) > 0)
            and sum(r["tokens"] for r in self.rounds) == self.total.sum()
            and sum(r["count"] for r in self.rounds) == SIZE[self.mask].sum(),
            "Invalid physical bill",
        )


def exhaustive(prior, store):
    n = len(prior)
    i, j = np.indices((n, 8)).reshape(2, -1)
    raw = store.buy(i, j)
    marks = prior.astype(float) + 1.5 * strength(raw).reshape(n, 8)
    return Answer(store.charged(), (2 * marks.argmax(1) + 1).astype(np.uint8))


def one(rich, store):
    p = rich.values["source"]
    p = p / np.maximum(1.0, p.sum(1, keepdims=True))
    j = p.argmax(1)
    store.buy(np.arange(len(j)), j)
    return Answer(store.charged(), (2 * j + 1).astype(np.uint8)).checked(rich.y)


def mixture(base, store, idx):
    n = base.n
    require(
        idx.shape == (n,) and idx.dtype.kind in "iu" and idx.min() >= 0 and idx.max() < len(FIXED),
        "Wrong attribution",
    )
    rich = base.x.rich.values["source"]
    rich = rich / np.maximum(1.0, rich.sum(1, keepdims=True))
    p = np.where((idx == 0)[:, None], rich, base.p)
    wide = (idx == 0) | (idx == 2)
    w = np.where(wide[:, None], weights(base.locator, 2, 32), weights(base.locator, 2, 8))
    ranked = np.argsort(-p * w, axis=1, kind="stable")
    i, h = np.nonzero(np.arange(8) < DEPTH[idx, None])
    j = ranked[i, h]
    raw = store.buy(i, j)
    plain = base.prior[i, j] + 1.5 * strength(raw)
    hard = (np.argsort(base.locator, axis=1) >= 3)[i, j]
    v = np.empty(len(i))
    known = idx[i]
    for k in range(len(FIXED)):
        t = known == k
        if not t.any():
            continue
        a, b = i[t], j[t]
        if k == 0:
            v[t] = plain[t] + BONUS[2] * np.log(w[a, b])
        elif k in (1, 2):
            kind = "high_rank" if k == 1 else "rich"
            informed = k == 2
            model = base.x.rich if informed else base.x.weak
            odds = accord.odds(model.after(a, b, raw[t]))
            v[t] = accord.score(plain[t], np.log(w[a, b]), kind, {informed: odds})
        else:
            odds = capacity.to_odds(base.x.weak.after(a, b, raw[t]))
            v[t] = capacity.vote(
                "thirteen" if k == 3 else "locator", plain[t], odds, hard[t], b >= 3, w[a, b]
            )
    mark = np.full((n, 8), -np.inf)
    mark[i, j] = v
    return Answer(store.charged(), (2 * mark.argmax(1) + 1).astype(np.uint8)).checked(base.y)


@dataclass
class Delivery:
    choice: Answer
    physical: Decision
    stops: np.ndarray | None = None
    proposal: np.ndarray | None = None
    rounds: int = 0


def decide(method, store, rich, weak, state, quote, models, seed):
    """No identities, reference offsets, source marks or difficult groups are passed here."""
    require(method in FIELD, "Unknown reader")
    if method == "one":
        a = one(rich, store)
        return Delivery(a, a.act)
    after = 0.0 if method == "vote" else 1.0
    x = Mixed(rich, weak, 0.75, after)
    if method in INDEPENDENT:
        x.before_time = 0.75
        rule, count = models["independent"][INDEPENDENT[method]]
        require(count is None and (rule.before, rule.after_time) == (0.75, after), "Wrong rule")
        a = Search(x, models["law"]).run(rule, store.buy)
        return Delivery(a, a.act)
    if method == "selective":
        base = Opening(x, models["law"], state, models["prior"])
        value = One(base.y["lengths"], lambda i, j: quote(i, j, False)[0])
        a = base.serve(models["selected"], store.buy, value)
        return Delivery(a, a.act, value.rank, value.packet)
    base = Reader(x, models["law"])
    if method == "mixture":
        a = mixture(base, store, assignment(base.n, models["shares"], seed))
        return Delivery(a, a.act)
    i = np.arange(base.n)
    j = base.p.argmax(1)
    packet, extra = quote(i, j, True)
    obs = Quote.load(dict(pointer=j, packet=packet, extra=extra), base.y["lengths"])
    _, v = obs.observe(state, j, True)
    forecast = models["forecast"].predict(v["span"])
    first = capacity.opening(base.p, weights(base.locator, 2, 8), j, forecast)["blend"]
    result = execute(base, store.buy, j, first, base.n, SCHEDULES[method])
    return Delivery(result.final, result.charged, j, packet, len(result.rounds) - result.initial)
