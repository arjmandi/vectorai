"""Reconstruct scores from exact returned text and separately priced audit prefixes."""

from dataclasses import dataclass

import numpy as np

from .cherry import terminal
from .guava import Bursts, verify
from .guten import check
from .mango_replay import quoted
from .mango_stats import DRAWS, SEED, envelope
from .pansy import PRODUCT
from .sundew_grade import packages
from .tilt import weights

METRICS = ("f1", "source", "late", "hard", "exact", "supported")


def select(z, e, k):
    n = len(z["p"])
    check(k.shape == (n,) and (k >= 0).all() and (k <= e["depth"]).all())
    order = e["order"].astype(int)
    visible = np.zeros((n, 8), bool)
    i, t = np.nonzero(np.arange(8) < k[:, None])
    j = order[i, t]
    check((j >= 0).all() and (j < 8).all() and (e["credit"][i, j] > 0).all())
    visible[i, j] = True
    check(np.array_equal(visible.sum(1), k))
    best = np.where(visible, e["score"], -np.inf).argmax(1)
    cost = weights(z["rank"], 2, 32)
    choice = terminal(
        z["p"],
        e["posterior"],
        cost,
        visible,
        best,
        e["peak"],
        e["nonempty"].astype(bool),
        z["choices"][:, PRODUCT, 5:7].min(1),
        z["nonempty"],
    )
    w = np.arange(n)
    paid = choice < 8
    loc = np.where(paid, choice, z["leader"])
    check(np.array_equal(visible[w, loc], paid))
    points = np.where(paid[:, None], e["raw"][w, loc, :2], z["endpoints"])
    check(np.array_equal(points, points.astype(int)))
    return choice, np.column_stack((z["ids"][w, loc], points.astype(int)))


def words(indices, docs):
    return np.array([[j, *quoted(docs, j, a, b)] for j, a, b in indices], int)


def value(points, data, question, mask, assess):
    n = len(points)
    check(n == len(question) and points.shape == (n, 3))
    exact, f1 = np.array(
        [
            assess(data.docs[j][lo:hi], data.refs[i])
            for i, (j, lo, hi) in zip(question, points, strict=True)
        ]
    ).T
    source = data.labels[question] == points[:, 0]
    return np.column_stack((f1, source, f1 * mask["late"], f1 * mask["hard"], exact, f1 * source))


def scores(z, e, data, question, mask, assess):
    n = len(question)
    original, where = select(z, e, z["depth"])
    check(np.array_equal(original, z["chosen"]))
    check(np.array_equal(words(where, data.docs), z["tags"][:, :3]))
    check(np.array_equal(z["raw"][z["credit"] > 0], e["raw"][z["credit"] > 0]))
    y = np.zeros((n, 9, len(METRICS)))
    for k in range(int(e["depth"].max()) + 1):
        age = np.minimum(k, e["depth"])
        _, points = select(z, e, age)
        y[:, k] = value(words(points, data.docs), data, question, mask, assess)
    check(
        np.array_equal(
            y[np.arange(n), z["depth"]], value(z["tags"][:, :3], data, question, mask, assess)
        )
    )
    check((y >= 0).all() and (y <= 1).all())
    return y


def replay(z, e, y, draws):
    bids = e["price"]
    depth = e["depth"]
    compiled = Bursts.make(bids, depth)
    n = len(depth)
    check(np.array_equal(compiled.tally(n, draws.budget[0]), z["depth"]))
    drift = np.arange(9) != z["depth"][:, None]
    values = np.concatenate((y, drift[:, :, None]), axis=2)
    w = draws.weight.astype("d")
    actual, calls = compiled.apply(draws.cluster, w, draws.budget, values)
    verify(
        bids,
        depth,
        compiled,
        draws.cluster,
        w,
        draws.budget,
        values,
        actual,
        (0, 488, 7055, len(w) - 1),
    )
    direct = y[np.arange(n), z["depth"]].sum(0)
    check(np.allclose(actual[0, :-1], direct, rtol=0, atol=1.0e-8))
    check(actual[0, -1] == 0 and calls[0] == z["depth"].sum())
    return actual[:, :-1], calls, actual[:, -1]


def difference(allowance, compare, label, x, y, count):
    d = 100 * (x - y)
    valid = np.isfinite(d)
    check(valid[0] and len(d) == DRAWS + 1)
    a, b = np.quantile(d[1:][valid[1:]], [0.025, 0.975])
    return dict(
        allowance=allowance,
        against=compare,
        metric=label,
        n=int(count),
        mine=100 * x[0],
        rival=100 * y[0],
        delta=d[0],
        lo=a,
        hi=b,
        draws=DRAWS,
        defined=int(valid.sum() - 1),
        seed=SEED,
    )


@dataclass
class Panel:
    count: np.ndarray
    envelope: np.ndarray
    reference: np.ndarray
    price: np.ndarray
    valid: np.ndarray

    def summary(self, b, actual, shuffled):
        raw, calls, changed = actual
        alt, fees, _ = shuffled
        n = self.count[:, 0]
        check((n > 0).all() and calls[0] == fees[0] == b and n[0] == 2048)
        f = calls / n
        floor = self.reference
        div = np.where(self.count > 0, self.count, np.nan)
        y = raw[:, :4] / div
        other = alt[:, :4] / div
        flat, line, mix = envelope(self.envelope, f)
        equal = fees == calls
        pairs = [
            difference(b, k, "f1", y[:, 0], v, n[0])
            for k, v in (("fixed", flat), ("exact_mixture", line), ("mixture", mix))
        ]
        for c, name in enumerate(METRICS[:4]):
            for k, v in (
                ("eight", floor[:, c]),
                ("shuffle" if equal.all() else "shuffle_actual_cost", other[:, c]),
            ):
                pairs.append(difference(b, k, name, y[:, c], v, self.count[0, c]))
        check(np.array_equal(np.isfinite(y).all(1) & np.isfinite(floor).all(1), self.valid))
        means = np.r_[y[0], raw[0, 4:] / n[0]]
        summary = dict(
            allowance=b,
            n=int(n[0]),
            late_n=int(div[0, 2]),
            hard_n=int(div[0, 3]),
            **dict(zip(METRICS, means, strict=True)),
            mean=f[0],
            different_bills=int((~equal).sum()),
            truncated=int((calls < np.floor(n * b / 2048)).sum()),
            changed_fraction=float((changed[1:] / n[1:]).mean()),
        )
        history = []
        for j, t in enumerate((0.0, 0.01)):
            v, p = packages(floor, y, f, mix, self.price[:, j], None, t)
            lo, hi = np.quantile(v["ratio"][1:][self.valid[1:]], [0.025, 0.975])
            history.append(
                dict(
                    allowance=b,
                    tolerance=t,
                    ratio=v["ratio"][0],
                    lo=lo,
                    hi=hi,
                    deficit=v["needed"][0],
                    joint_observed=int(p["joint"][0]),
                    draws=DRAWS,
                    defined=int(self.valid[1:].sum()),
                    **{k: int(a[1:][self.valid[1:]].sum()) for k, a in p.items()},
                )
            )
        return summary, pairs, history
