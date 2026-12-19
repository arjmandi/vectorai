"""Stop for a display, a fraction of optimum, or a full value. THEORY §§803–805."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .guten_inspect import Answer, Problem
from .guten_windows import exact
from .native import extension

RATIOS = {
    "address": (1, 1),
    "p99": (99, 100),
    "p95": (19, 20),
    "p90": (9, 10),
    "p80": (4, 5),
    "two_thirds": (2, 3),
    "half": (1, 2),
}
MODES = ("middle", "same_score", "same_address", "score", *RATIOS)


def answer(x, y):
    return Answer(np.asarray(x, "i4"), np.asarray(y, "i8"))


@dataclass(frozen=True)
class Evidence:
    problem: Problem
    ranges: np.ndarray
    ptr: np.ndarray

    @classmethod
    def from_lists(cls, problem, phrases):
        check(len(phrases) == problem.count)
        s = []
        ends = [0]
        for j, terms in enumerate(phrases):
            v = exact(terms, "i4").reshape(-1, 2)
            center = v[:, 0].astype("i8") + v[:, 1] - 1
            check(((center >= 2 * problem.left[j]) & (center < 2 * problem.right[j])).all())
            s.append(v)
            ends.append(ends[-1] + len(v))
        return cls(problem, np.concatenate(s), exact(ends, "i4"))

    def new(self):
        z = self.problem
        return extension("veto").Query(z.n, z.widths, self.ranges, self.ptr, z.cap)

    def supports(self, j):
        return self.ranges[self.ptr[j] : self.ptr[j + 1]]


@dataclass(frozen=True)
class Review:
    position: Answer
    rival: Answer
    violation: int
    influence: np.ndarray
    choices: int
    finished: bool


def certificate(service, rate, incumbent=None, limit=1_000_000):
    if rate is None:
        check(incumbent is None)
        xs, value, active, count, y = service.judge([], 1, 1, limit)
        r = answer(xs, y)
        return Review(r, r, value, np.asarray(active, "i8"), count, not any(active))
    p, q = rate
    current = answer(*service.incumbent()) if incumbent is None else answer(incumbent, [])
    x = current.x.tolist()
    xs, value, active, count, y = service.judge(x, p, q, limit)
    ok = value <= 0 and (p < q or value < 0 or tuple(xs[::-1]) >= tuple(x[::-1]))
    return Review(current, answer(xs, y), value, np.asarray(active, "i8"), count, ok)


@dataclass(frozen=True)
class Path:
    result: Answer
    order: tuple
    conditions: int
    integrations: int
    maximum: int
    violation: int


def inspect(support, get, name):
    """Call the response oracle only after selecting the next index."""
    check(name in MODES)
    data = support.problem
    original = name.startswith("same_") or name == "middle"
    need_score = name.endswith("score")
    rate = None if need_score else RATIOS.get(name, (1, 1))
    seen = {}
    service = None if name == "middle" else support.new()
    probes = solves = peak = 0
    while True:
        decision = None
        if service is not None:
            decision = certificate(service, rate)
            probes += 1
            solves += decision.choices + int(rate is not None)
            peak = max(peak, decision.choices)
            if decision.finished:
                return Path(
                    decision.position, tuple(seen), probes, solves, peak, decision.violation
                )
        if original:
            leader, weight = data.upper(seen)
            probes += 1
            solves += 1
            peak = max(peak, 1)
            if not weight.any():
                check(name == "middle")
                return Path(leader, tuple(seen), probes, solves, peak, 0)
        else:
            weight = decision.influence
        j = int(np.argmax(weight))
        check(weight[j] > 0 and j not in seen)
        term = seen[j] = data.verify(j, get(j))
        if service is not None:
            service.reveal(j, term.spans, term.weight)


def reduce(support, path, get, rate, cost):
    """Hindsight only. Keep the chosen plan and try removing each paid item by decreasing cost."""
    present = dict.fromkeys(path.order)
    probes = integrations = 0
    for j in sorted(path.order, key=lambda j: -int(cost[j])):
        z = support.new()
        for u in present:
            if u != j:
                t = get(u)
                z.reveal(u, t.spans, t.weight)
        c = certificate(z, rate, None if rate is None else path.result.x)
        probes += 1
        integrations += c.choices
        if rate is None:
            if c.finished:
                check(c.position.same(path.result))
                del present[j]
        elif c.finished:
            del present[j]
    return tuple(present), probes, integrations
