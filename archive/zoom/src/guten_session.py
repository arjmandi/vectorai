"""Choose what the device reads next from only the responses delivered so far."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .guten_bank import assemble
from .guten_clauses import all_cells, describe
from .guten_display import forecasts
from .guten_features import Features, feature_rows
from .guten_inspect import Answer, Problem, ceilings, divide, full, mass
from .guten_rank import CANDIDATES
from .guten_windows import solve

PRIMARY = "choose"
PARALLEL = "parallel"
ALL = "bounded"
BASE = ("read32", "read8", "read4", "read2", "initial")
STATIC = ("prior6", "prior3")
READERS = (PRIMARY, PARALLEL, ALL, *BASE, *STATIC)
DYNAMIC = (PRIMARY, PARALLEL)


def prior(models, plan):
    y = feature_rows(plan, "initial")
    return models.location("initial", y)["blend"]


def blank(plan):
    """Geometry placeholders for unrequested positions. Never pass these rows to a model."""
    shape = plan["ids"].shape
    tmp = np.zeros((*shape, 8), "i4")
    tmp[:, :, 0] = plan["left"]
    tmp[:, :, 1] = plan["left"] + 1
    tmp[:, :, 4:] = [0, 1, 1, 2]
    return dict(
        coords=tmp,
        starts=np.zeros((*shape, 8, 3), "f"),
        other=np.zeros((*shape, 28), "f"),
        reply_margin=np.zeros(shape),
        reply_raw=np.zeros(shape),
    )


def gather(z, i, j):
    return Features(
        z.names,
        z.x[i, j, None, :],
        z.anchor[i, j, None],
        z.edges[i, j, None, :],
        z.parent[i, j, None],
        z.width[i, j, None],
    )


def portions(models, library, questions, data, i, j, mode="reply"):
    value = describe(*library, questions, data, i, j, mode)
    logit = models.extent(mode, value)
    return assemble((len(i), 1), value, logit)


def observe(models, library, questions, plan, i, j, response):
    """No other answer entries are present in this invocation."""
    check(i.ndim == 1 and i.shape == j.shape and len(i) > 0)
    z = blank(plan)
    for k, a in z.items():
        a[i, j] = response[k.removeprefix("reply_")][:, 0]
    data = plan | z
    subset = gather(feature_rows(data, "read"), i, j)
    s = models.location("read", subset)["blend"][:, 0]
    r = portions(models, library, questions, data, i, j)
    return s, r["extent"][:, 0], r["mass"][:, 0]


def default_terms(models, library, questions, plan, i, j, score):
    r = portions(models, library, questions, plan, i, j, "syntax")
    price = mass(score[i, j])
    return [
        divide(x, p, v) for x, p, v in zip(r["extent"][:, 0], r["mass"][:, 0], price, strict=True)
    ]


def ordinary(models, library, questions, plan, n, reader, response):
    """The original prefix readers retain only the eight most promising observed regions."""
    check(reader in BASE)
    data = plan.copy()
    if reader == "initial":
        check(response is None)
        mode = "initial"
        count = CANDIDATES
        cut = "syntax"
    else:
        mode = "read"
        count = int(reader[4:])
        cut = "reply"
        check(response["margin"].shape == (len(questions) * count, 1))
        for k in ("coords", "starts", "other", "raw", "margin"):
            name = "reply_" + k if k in ("raw", "margin") else k
            data[name] = response[k].reshape(len(questions), count, *response[k].shape[2:])
        # Only the initial ranking can have columns beyond the purchased prefix.
        data = {k: v[:, :count] for k, v in data.items()}
    y = feature_rows(data, mode, count)
    v = models.location(mode, y)
    i, j = all_cells((len(questions), count))
    a = describe(*library, questions, data, i, j, cut)
    v.update(assemble((len(questions), count), a, models.extent(cut, a)))
    plans = []
    for args in forecasts(v, n, "blend", "clause"):
        r = solve(*args, n)
        plans.append(Answer(r.start[0], r.gain[0]))
    return plans


@dataclass
class Session:
    method: str
    score: np.ndarray
    jobs: tuple
    observed: list
    views: list
    history: np.ndarray
    progress: np.ndarray
    bounds: np.ndarray
    turn: int = 0

    @classmethod
    def begin(cls, method, plan, n, score, delta):
        check(method in (*DYNAMIC, ALL, *STATIC))
        q = len(score)
        check(score.shape == (q, CANDIDATES))
        jobs = tuple(
            Problem(a, b, c, n)
            for a, b, c in zip(plan["left"], plan["right"], ceilings(score, delta), strict=True)
        )
        history = np.zeros(score.shape, "i2")
        return cls(
            method,
            score,
            jobs,
            [{} for _ in jobs],
            [None] * q,
            history,
            np.zeros(q, "i2"),
            np.full(q, 2**60, "i8"),
        )

    def choose(self):
        check(self.method in DYNAMIC or self.turn == 0)
        if self.method == ALL:
            return all_cells(self.score.shape)
        if self.method in STATIC:
            count = int(self.method.removeprefix("prior"))
            j = np.argsort(-self.score, axis=1, kind="stable")[:, :count]
            return np.repeat(np.arange(len(j)), count), j.ravel()
        i = []
        j = []
        for r, p in enumerate(self.jobs):
            if self.views[r] is not None:
                continue
            top, amount = p.upper(self.observed[r])
            self.progress[r] += 1
            check(top.total <= self.bounds[r])
            self.bounds[r] = top.total
            if not amount.any():
                self.views[r] = top
                continue
            fetch = (int(np.argmax(amount)),) if self.method == PRIMARY else np.flatnonzero(amount)
            i.extend([r] * len(fetch))
            j.extend(fetch)
        return np.asarray(i, "i4"), np.asarray(j, "i4")

    def add(self, i, j, scores, spans, prob):
        check(len(i) > 0 and not self.history[i, j].any() and self.turn < CANDIDATES)
        self.turn += 1
        self.history[i, j] = self.turn
        for r, col, m, a, z in zip(i, j, mass(scores), spans, prob, strict=True):
            p = self.jobs[r]
            check(col not in self.observed[r])
            t = divide(a, z, min(int(m), int(p.cap[col])))
            self.observed[r][int(col)] = p.verify(col, t)

    def complete(self, models, library, questions, plan):
        if self.method in DYNAMIC:
            check(all(t is not None for t in self.views))
            return self.views
        terms = [r.copy() for r in self.observed]
        if self.method in STATIC:
            i, j = np.nonzero(self.history == 0)
            for u, v, t in zip(
                i, j, default_terms(models, library, questions, plan, i, j, self.score), strict=True
            ):
                terms[u][v] = self.jobs[u].verify(v, t)
        self.views = [
            full(tuple(z[j] for j in range(p.count)), p.n, p.widths)
            for z, p in zip(terms, self.jobs, strict=True)
        ]
        self.progress[:] = 1
        return self.views

    def audit(self, reference):
        """Counterfactual comparison after timing. Use the same observed replies at every paid site."""
        check(self.method in DYNAMIC and reference.method == ALL)
        check(np.array_equal(self.score, reference.score))
        different = 0
        changed_amount = 0
        changed_text = 0
        for i, p in enumerate(self.jobs):
            facts = self.observed[i]
            ordinary = reference.observed[i]
            check(
                np.array_equal(p.cap, reference.jobs[i].cap)
                and np.array_equal(p.left, reference.jobs[i].left)
                and np.array_equal(p.right, reference.jobs[i].right)
            )
            for j, t in facts.items():
                different += int(
                    not np.array_equal(t.spans, ordinary[j].spans)
                    or not np.array_equal(t.weight, ordinary[j].weight)
                )
            full_data = [facts.get(j, ordinary[j]) for j in range(CANDIDATES)]
            check(full(full_data, p.n, p.widths).same(self.views[i]))
            changed_amount += int(not np.array_equal(self.views[i].gain, reference.views[i].gain))
            changed_text += int(not np.array_equal(self.views[i].x, reference.views[i].x))
        return dict(
            acquired=int((self.history > 0).sum()),
            different=different,
            scores=changed_amount,
            displays=changed_text,
            certificates=len(self.jobs),
        )
