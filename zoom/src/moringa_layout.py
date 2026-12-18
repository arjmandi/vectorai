"""Independent replay of all proposed word locations before opening human references."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from .caraway_scope import Scope
from .guten import check
from .kapok_learn import FAMILIES
from .kapok_response import hull
from .moringa import ORDER, SCALE, Solver, close, distribution, masses
from .oregano_place import audit, pin


@dataclass(frozen=True)
class Case:
    family: str
    rule: str = "pinned"

    @property
    def guard(self):
        return "cue" if self.rule == "cue" else "wide"

    @property
    def limit(self):
        return 1 if self.rule == "one" else 3

    @property
    def methods(self):
        return ("cross", "ends", "outer") + (("parts", "cycle") if self == PRIMARY else ())


PRIMARY = Case("complete")
CASES = (
    *(Case(k) for k in FAMILIES),
    Case("complete", "unpinned"),
    Case("complete", "one"),
    Case("complete", "cue"),
    Case("page", "cue"),
    Case("identity", "cue"),
)
SCHEDULE = tuple((c, k) for c in CASES for k in c.methods)
STEPS = tuple(1 if k in ("ends", "outer") else 17 for _, k in SCHEDULE)
STOP = ("5", "9", "17", "adaptive")
INITIAL = (*ORDER, "first", "free")


@dataclass(frozen=True)
class Method:
    case: Case
    kind: str
    point: str

    @property
    def name(self):
        return f"moringa_{self.case.family}_{self.case.rule}_{self.kind}_{self.point}"

    @property
    def nested(self):
        return self.point not in ("free", "independent")

    @property
    def direct(self):
        return not (self.case.family == "complete" and self.kind == "cross" and self.point in STOP)

    @property
    def matched(self):
        return self.direct and self.case.guard == "wide" and self.nested


def choices(k):
    first = INITIAL if k in ("cross", "ends", "outer") else ()
    later = (*STOP, "independent") if k in ("parts", "cross", "cycle") else ()
    return (*first, *later)


METHODS = tuple(Method(c, k, t) for c, k in SCHEDULE for t in choices(k))
NAMES = tuple(m.name for m in METHODS)
FOCUS = METHODS.index(Method(PRIMARY, "cross", "17"))
OWNER = np.asarray([CASES.index(m.case) for m in METHODS])
FAMILY = np.asarray([FAMILIES.index(m.case.family) for m in METHODS])
POINTS = np.cumsum([0, *STEPS])
PASSES = tuple(slice(a, z) for a, z in zip(POINTS[:-1], POINTS[1:], strict=True))


class Inspector:
    """Check all *original* components, independent of the C++ transformation of the rewards."""

    def __init__(self, b, ids):
        active = np.arange(b.words.shape[1])[None, :] < b.counts[:, None]
        a, z = b.words[active].T
        check((a >= 0).all() and (a < z).all() and (z <= len(ids)).all())
        check(np.array_equal(np.column_stack([ids[a], ids[z - 1] + 1]), b.orig[active]))
        a0, z1 = a[a > 0], z[z < len(ids)]
        check((ids[a0 - 1] < ids[a0]).all() and (ids[z1 - 1] < ids[z1]).all())
        self.a, self.z = a, z
        self.indices = np.cumsum(b.counts) - b.counts

    def visible(self, x):
        contained = ((x[..., 0, None] <= self.a) & (x[..., 1, None] >= self.z)).any(-2)
        return np.logical_and.reduceat(contained, self.indices, axis=-1)

    def verify(self, v, w, kind, ids, scope, lock, limit):
        x = np.concatenate([v.baseline, v.path, v.free])
        n = len(v.path)
        uniform = np.arange(len(x)) < len(x) - n
        _, counts, _ = audit(x, ids, scope, uniform, [(lock, np.arange(len(x)))])
        check((counts <= limit).all())
        paid = self.visible(x) @ w.astype("i8")
        check(np.array_equal(paid[len(ORDER) : -n], v.history[:, :3]))
        first = max(range(len(ORDER)), key=lambda j: (int(paid[j].sum()), *paid[j]))
        check(int(v.history[0, 4]) == first and np.array_equal(v.path[0], v.baseline[first]))
        if kind != "outer":
            check((v.history[:, 3] <= np.minimum.accumulate(v.history[:, 7:].sum(1))).all())
        check((paid[uniform].sum(1) <= v.history[-1, 3]).all())
        return x, paid


def stop(v):
    ok = np.flatnonzero(v.gap * 1000 <= SCALE)
    return int(ok[0]) if len(ok) else len(v.path) - 1


def keep(v, x, paid, kind):
    n = len(v.path)
    first = [*range(len(ORDER)), len(ORDER), len(x) - n]
    if n == 1:
        return x[first], paid[first]
    check(n == 17)
    seq = first if kind == "cross" else []
    seq.extend(len(ORDER) + j for j in (4, 8, 16, stop(v)))
    # Earliest path, then first independent display in the same sweep.
    order = np.r_[
        np.arange(len(ORDER)),
        np.column_stack([np.arange(n) + len(ORDER), np.arange(n) + len(x) - n]).ravel(),
    ]
    j = order[paid[order].argmax(0)], np.arange(3)
    return np.concatenate([x[seq], x[j][None]]), np.vstack([paid[seq], paid[j]])


def apply(p, b, rec, winners, cut):
    ids, score, logits, outer, support = rec
    check(len(winners) == len(FAMILIES) and np.array_equal(support, b.support))
    selected = ids[winners]
    scores = score[winners, 0]
    issued = scores >= cut[winners, 0]
    inspector = Inspector(b, p.ids)
    guards = {k: Scope.make(p.bits, k) for k in ("cue", "wide")}
    check(np.array_equal(hull(b, guards["wide"]), outer))
    sources = {k: (np.flatnonzero(g.valid), close(g, b)) for k, g in guards.items()}
    pmf = {}
    stats = []
    for pos, k in enumerate(FAMILIES):
        y = logits[:, winners[pos]]
        prob, outside = distribution(y)
        j = selected[pos]
        check(
            j == y.argmax()
            and np.isclose(
                y[j] - np.logaddexp(logsumexp(y), 0.0), scores[pos], rtol=0.0, atol=1.0e-9
            )
        )
        w = masses(prob)
        stats.append([outside, float(np.abs(prob - w / SCALE).sum() / 2)])
        pmf[k] = w

    displays, values, steps, locks, durations = [], [], [], [], []
    for c in CASES:
        scope = guards[c.guard]
        top = b.unit(selected[FAMILIES.index(c.family)])
        lock = [] if c.rule == "unpinned" else pin(scope, top, c.limit)
        locks.append(bool(lock))
        calc = Solver(*sources[c.guard], lock, top[0][0], limit=c.limit)
        w = pmf[c.family]
        first = None
        for k in c.methods:
            t = perf_counter()
            v = calc.solve(w, k, 1 if k in ("ends", "outer") else 17)
            durations.append(perf_counter() - t)
            if c.guard == "wide":
                check(
                    (v.cost >= b.cost).all()
                    if lock or c.limit == 1
                    else np.array_equal(v.cost, b.cost)
                )
            if k == "cross":
                first = v
            if k in ("parts", "cycle"):
                check(
                    np.array_equal(first.baseline, v.baseline)
                    and np.array_equal(first.free[0], v.free[0])
                )
            x, paid = inspector.verify(v, w, k, p.ids, scope, lock, c.limit)
            runs, numbers = keep(v, x, paid, k)
            check(len(runs) == len(choices(k)))
            displays.append(runs)
            values.append(numbers)
            steps.append(v.history)
    history = np.concatenate(steps)
    check(int(history.max()) <= np.iinfo("i").max)
    d = dict(
        runs=np.concatenate(displays),
        value=np.concatenate(values).astype("i"),
        history=history.astype("i"),
        locked=np.asarray(locks),
        selected=selected,
        issued=issued,
        stats=np.asarray(stats),
    )
    return d, np.asarray(durations)


def validate(d):
    n = len(d["runs"])
    shapes = dict(
        runs=(len(METHODS), 3, 3, 2),
        value=(len(METHODS), 3),
        history=(sum(STEPS), 10),
        locked=(len(CASES),),
        selected=(len(FAMILIES),),
        issued=(len(FAMILIES),),
        stats=(len(FAMILIES), 2),
    )
    check(set(d) == set(shapes) and all(d[k].shape == (n, *s) for k, s in shapes.items()))
    check(np.isfinite(d["stats"]).all() and (d["stats"] >= 0).all() and (d["stats"] <= 1).all())
    check((d["history"] >= 0).all() and (d["value"] >= 0).all() and (d["value"] <= SCALE).all())
    check((d["selected"] >= 0).all() and d["locked"].dtype == d["issued"].dtype == bool)
    check(
        (np.diff(d["value"][:, [j for j, m in enumerate(METHODS) if m.nested]], axis=2) >= 0).all()
    )
    return d
