"""Independent request features and the predeclared two-stage and simultaneous fits."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .guten import check
from .hibiscus import Contrast, fit
from .lavender import compress
from .lavender_fit import features, normalized
from .lilac import structure
from .myrtle import labels

FORMS = ("current", "products", "previous")
PENALTIES = (1, 10, 100)
FIRST = ("conditional", "half", "double", "ordinary", "shuffle")
SECOND = (("row", 1), ("single", 1), ("row", 2), ("single", 2), ("constant", 1))
FULL = ("row", "single", "half", "double")
WEIGHT = {"half": 0.5, "double": 2.0}
FAMILIES = ("primary", "conditional", "combined", "shuffle", "ordinary", "simultaneous", "direct")


@dataclass(frozen=True)
class Spec:
    form: str
    ridge: int
    response: str
    calibration: str
    scale: int

    @property
    def tag(self):
        return f"{self.form}_{self.ridge}_{self.response}_{self.calibration}_{self.scale}"

    def accepts(self, family):
        staged = self.calibration != "full"
        if family == "primary":
            return staged and self.response in ("conditional", "half", "double")
        if family in ("conditional", "ordinary", "shuffle"):
            return staged and self.response == family
        if family in ("combined", "simultaneous"):
            return self.response in WEIGHT and staged == (family == "combined")
        check(family == "direct")
        return self.response in ("shuffle", "ordinary", "row", "single")


def menu():
    items = []
    for f in FORMS:
        for rho in PENALTIES:
            items.extend(Spec(f, rho, k, j, u) for k in FIRST for j, u in SECOND)
            items.extend(Spec(f, rho, k, "full", 1) for k in FULL)
    check(len(set(items)) == len(items) == 261)
    return items


def matrices(raw, form):
    check(form in FORMS)
    a = features(raw, form)
    b = compress(raw)[:, :1].reshape(len(a), 1, -1)
    x = a - a[:, :1]
    check(b.shape == (len(a), 1, 18) and np.isfinite(x).all())
    return x, np.broadcast_to(b, (len(b), 4, b.shape[-1]))


def standard(x, y):
    a, b = normalized(x)
    return a, b, (x - a) / b, (y - a) / b


def column(x):
    return np.column_stack((x, np.ones(len(x))))


def digest(*values):
    return sha256(b"".join(np.ascontiguousarray(t, "d").tobytes() for t in values)).hexdigest()


def predict(train, supervision, query, form):
    use = supervision.y >= 0
    known = supervision.y[use]
    truth = Contrast.make(known, supervision.same[use])
    placebo = Contrast.make(known, supervision.random[use])
    x, q = (y.reshape(-1, y.shape[-1])[use] for y in train)
    xx, qq = (y.reshape(-1, y.shape[-1]) for y in query)
    a, b, x, xx = standard(x, xx)
    c, d, q, qq = standard(q, qq)
    x1, xx1 = column(x), column(xx)
    q1, qq1 = column(q), column(qq)
    scale_hash = digest(a, b, c, d)
    n = len(query[0])

    for penalty in PENALTIES:
        rho = penalty / 100
        for response in FIRST:
            fixed = response in ("conditional", "shuffle")
            training = placebo if response == "shuffle" else truth
            kind = "conditional" if fixed else "row"
            weight = WEIGHT.get(response, 0.0)
            v, vv = (x, xx) if fixed else (x1, xx1)
            beta, r = fit(v, 0.0, training, kind, weight, rho, not fixed)
            score, seen = v @ beta, vv @ beta
            for calibration, multiplier in SECOND:
                item = Spec(form, penalty, response, calibration, multiplier)
                bias = calibration == "constant"
                value, view = (q1[:, -1:], qq1[:, -1:]) if bias else (q1, qq1)
                k = "row" if bias else calibration
                delta, s = fit(value, multiplier * score, training, k, 0.0, rho, True)
                z = multiplier * seen + view @ delta
                yield (
                    item,
                    z.reshape(n, 4, 3),
                    metadata(item, r, s, scale_hash, digest(beta, delta)),
                )
        u, uu = np.c_[x, q1], np.c_[xx, qq1]
        for kind in FULL:
            item = Spec(form, penalty, kind, "full", 1)
            rule = "row" if kind in WEIGHT else kind
            beta, r = fit(u, 0.0, truth, rule, WEIGHT.get(kind, 0.0), rho, True)
            z = uu @ beta
            yield item, z.reshape(n, 4, 3), metadata(item, r, None, scale_hash, digest(beta))


def metadata(spec, first, second, scaling, parameters):
    if second is None:
        second = {k: 0 for k in first}
    return dict(
        tag=spec.tag,
        scaling=scaling,
        parameters=parameters,
        **{"fit_" + k: v for k, v in first.items()},
        **{"offset_" + k: v for k, v in second.items()},
    )


def choices(raw, votes):
    items = menu()
    check(votes.shape == (len(raw), 4, len(items)) and votes.min() >= 0 and votes.max() < 3)
    hit = votes[:, 1:] == labels(raw)[:, None, None]
    groups = structure(raw)
    count = sum(hit[list(g.values())].all(0).astype("i") for g in groups.values())
    individual = hit.sum((0, 1))
    direct = count[:, [q.accepts("direct") for q in items]].max(1)
    records = []
    for family in FAMILIES:
        pool = [j for j, t in enumerate(items) if t.accepts(family)]

        def criterion(j):
            return int((count[:, j] - direct).min()), int(count[:, j].sum()), int(individual[j]), -j

        j = max(pool, key=criterion)
        records.append(
            dict(
                group=family,
                pool=len(pool),
                index=j,
                name=items[j].tag,
                worst=criterion(j)[0],
                total=criterion(j)[1],
                individual=individual[j],
                short=count[0, j],
                middle=count[1, j],
                long=count[2, j],
                groups=len(groups),
                ref48=direct[0],
                ref112=direct[1],
                ref224=direct[2],
            )
        )
    return records
