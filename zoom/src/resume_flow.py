"""Conditional execution and exact expected cost on a fixed list of full replies."""

from dataclasses import dataclass

import numpy as np

from .native import extension
from .resume_law import Policy
from .sentry_coin import D
from .shield_flow import Measure


@dataclass
class Service:
    policy: Policy
    n: int

    def __post_init__(self):
        if type(self.n) is not int or self.n < 1 or self.policy.overall.allow != self.n // 100:
            raise ValueError("Check deployment size")
        self.overall = 0
        self.group = 0
        self.completed = 0
        self.pos = 0
        self.reopened = 0
        self.paused = 0
        self.offered = 0
        self.audits = 0
        self.exhausted = 0

    @property
    def closed(self):
        return self.overall == self.policy.overall.stages

    def run(self, short, full, draw):
        if self.pos >= self.n:
            raise ValueError("Too many queries")
        self.pos += 1
        g = self.policy.group.certificate(self.completed)
        waiting = self.group > g.limit and not self.closed
        if self.closed:
            self.exhausted += 1
        elif waiting:
            self.paused += 1
        else:
            answer = short(self.overall)
            if answer is not None:
                self.offered += 1
                u = draw(D)
                if type(u) is not int or not 0 <= u < D:
                    raise ValueError("Check uniform integer")
                a = self.policy.overall.rates[self.overall]
                if u >= max(a, g.check):
                    return answer
                self.audits += 1
                final, late = full()
                if answer != final:
                    self.overall += int(u < a)
                    self.group += int(late and u < g.check)
                self.completed += int(late)
                return final
        final, late = full()
        self.completed += int(late)
        if waiting and self.group <= self.policy.group.certificate(self.completed).limit:
            self.reopened += 1
        return final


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
        or law.overall.allow != n // 100
    ):
        raise ValueError("Check offer layout")
    count = int(late.sum())
    raw = np.column_stack([bad.astype("i"), np.full(n, -1, "i")])[np.arange(n)[:, None], picked]
    probs, record, disabled = extension("resume").run(
        raw, late.astype("i"), np.asarray(law.overall.rates, "i"), law.group.table(count), D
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
        or abs((record[:, 4] - record[:, 5]).sum() - probs.sum()) > 1e-7
    ):
        raise ArithmeticError("Broken probability calculation")
    names = (
        "disabled",
        "paused",
        "withheld_offers",
        "reopened",
        "offered",
        "checked",
        "caught",
        "group_caught",
        "paused_after_error",
    )
    summary = dict(zip(names, record.sum(0), strict=True))
    summary.update(exhaust=disabled, early=probs.sum())
    startup = int(law.group.certificate(0).limit < 0)
    if not -1e-7 <= summary["paused_after_error"] + startup - summary["reopened"] <= 1 + 1e-7:
        raise ArithmeticError("Invalid pause count")
    return Measure(weights, summary)


def replay(x, cuts, late, law, seed):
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
    if r.completed != int((late & ~stopped).sum()) or r.offered - r.audits != int(stopped.sum()):
        raise ArithmeticError("Missing or repeated audit")
    wrong = x.decisions[np.arange(n), ids] != x.decisions[:, -1]
    hard = (late & wrong).cumsum()
    limits = late.cumsum() // 20
    return ids, dict(
        audits=r.audits,
        offers=r.offered,
        paid_late=r.completed,
        closed=int(r.closed),
        held=r.paused,
        disabled=r.exhausted,
        reopened=r.reopened,
        caught=r.overall,
        late_caught=r.group,
        mistakes=int(wrong.sum()),
        over=max(0, int(wrong.sum()) - law.overall.allow),
        late_errors=int(hard[-1]),
        late_over=max(0, int(hard[-1] - limits[-1])),
        prefix_over=max(0, int((hard - limits).max())),
    )
