"""A streaming implementation plus an offline evaluator for the finite two-counter rule."""

from dataclasses import dataclass

import numpy as np

from .native import extension
from .sentry_coin import D
from .shield_law import Guard


@dataclass
class Service:
    policy: Guard
    n: int

    def __post_init__(self):
        if type(self.n) is not int or self.n < 1 or self.policy.overall.allow != self.n // 100:
            raise ValueError("Check stream length")
        self.overall = 0
        self.group = 0
        self.verified = 0
        self.pos = 0
        self.offered = 0
        self.checked = 0
        self.unready = 0
        self.disabled = 0

    @property
    def closed(self):
        return self.overall >= self.policy.overall.stages or self.group >= self.policy.k

    def run(self, short, complete, coin):
        """A missing proposal means full service. Membership is read only after completion."""
        if self.pos >= self.n:
            raise ValueError("Unexpected extra question")
        self.pos += 1
        g = self.policy.member_rate(self.verified)
        if self.closed:
            self.disabled += 1
        elif g > D:
            self.unready += 1
        else:
            s = short(self.overall)
            if s is not None:
                self.offered += 1
                a = self.policy.overall.rates[self.overall]
                u = coin(D)
                if type(u) is not int or not 0 <= u < D:
                    raise ValueError("Need a uniform integer")
                if u >= max(a, g):
                    return s
                result, late = complete()
                self.checked += 1
                if s != result:
                    self.overall += int(u < a)
                    self.group += int(late and u < g)
                self.verified += int(late)
                return result
        result, late = complete()
        self.verified += int(late)
        return result


@dataclass(frozen=True)
class Measure:
    weights: np.ndarray
    expected: dict


def project(picked, bad, late, law):
    n, d = bad.shape
    a = law.overall.stages
    if (
        late.shape != (n,)
        or late.dtype != bool
        or n < 1
        or d < 1
        or bad.dtype != bool
        or picked.shape != (n, a)
        or picked.dtype.kind not in "iu"
        or picked.min() < 0
        or picked.max() > d
    ):
        raise ValueError("Check offer layout")
    count = int(late.sum())
    if law.rule == "known" and law.known_count != count:
        raise ValueError("Incorrect oracle")
    raw = np.column_stack([bad.astype("i"), np.full(n, -1, "i")])[np.arange(n)[:, None], picked]
    probs, record, disabled = extension("shield").run(
        raw, late.astype("i"), np.asarray(law.overall.rates, "i"), law.table(count), law.k, D
    )
    weights = np.zeros((n, d + 1))
    for j in range(a):
        weights[np.arange(n), picked[:, j]] += probs[:, j]
    weights[:, -1] = 1 - weights[:, :-1].sum(1)
    if (
        probs.min() < 0
        or weights.min() < -2e-10
        or abs(1.0 - weights.sum(1)).max() > 2e-10
        or not np.isfinite(weights).all()
        or abs((record[:, 2] - record[:, 3]).sum() - probs.sum()) > 1e-7
    ):
        raise ArithmeticError("Broken probability calculation")
    names = ("disabled", "withheld_offers", "offered", "checked", "caught", "group_caught")
    summary = dict(zip(names, record.sum(0), strict=True))
    summary.update(exhaust=disabled, early=probs.sum())
    return Measure(weights, summary)


def replay(x, cuts, late, law, seed):
    """Lazy proposal and lazy final answer. The grader alone knows every membership mask."""
    n, d = x.score.shape
    if cuts.shape != (n, law.overall.stages) or late.shape != (n,) or late.dtype != bool:
        raise ValueError("Check study")
    r = Service(law, n)
    draws = np.random.default_rng(seed).integers(D, size=n)
    ids = np.full(n, d, int)
    for i in range(n):

        def proposal(stage, i=i):
            for j in range(d):
                if x.score[i, j] >= cuts[i, stage]:
                    ids[i] = j
                    return x.decisions[i, j]
            return None

        def finish(i=i):
            ids[i] = d
            return x.decisions[i, d], bool(late[i])

        result = r.run(proposal, finish, lambda _, i=i: int(draws[i]))
        if result != x.decisions[i, ids[i]]:
            raise ArithmeticError("Different returned address")
    stopped = ids < d
    if r.verified != int((late & ~stopped).sum()) or r.offered - r.checked != int(stopped.sum()):
        raise ArithmeticError("Missing or repeated audit")
    wrong = x.decisions[np.arange(n), ids] != x.decisions[:, -1]
    hard = (late & wrong).cumsum()
    limits = late.cumsum() * law.percent // 100
    return ids, dict(
        audits=r.checked,
        offers=r.offered,
        paid_late=r.verified,
        closed=int(r.closed),
        held=r.unready,
        disabled=r.disabled,
        caught=r.overall,
        late_caught=r.group,
        mistakes=int(wrong.sum()),
        over=max(0, int(wrong.sum()) - law.overall.allow),
        late_errors=int(hard[-1]),
        late_over=max(0, int(hard[-1] - limits[-1])),
        prefix_over=max(0, int((hard - limits).max())),
    )
