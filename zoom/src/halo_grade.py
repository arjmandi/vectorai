"""Frozen opening choices and calibration tests. None of the policies receives grades."""

import numpy as np

from .beacon import require
from .halo import BASE, VIEWS
from .tilt import weights

KEYS = (*BASE, *VIEWS)
STEPS = (10, 25, 40, 50)
GATES = ("missing", "weighted")
PAIRS = (
    ("rates", "word"),
    ("heads", "word"),
    ("unit", "word"),
    ("times", "unit"),
    ("rates", "times"),
    ("rates", "heads"),
    ("local", "word"),
    ("flow", "local"),
    ("joined", "flow"),
    ("joined", "rates"),
    ("repair", "word"),
)
METRICS = ("mse", "bias", "f1", "source", "late", "hard", "positive", "negative")


def risk(prior, j, locator, score, gate):
    require(
        prior.shape == (len(j), 8)
        and np.isfinite(prior).all()
        and (prior > 0).all()
        and (prior < 1).all()
        and gate in GATES
        and locator.shape == prior.shape
        and np.all(np.sort(locator, axis=1) == np.arange(8))
        and score.shape == (len(j),)
        and np.isfinite(score).all()
        and (score >= 0).all()
        and (score <= 1).all()
        and j.dtype.kind in "iu"
        and j.ndim == 1
        and ((j >= 0) & (j < 8)).all(),
        "Invalid quotation forecasts",
    )
    p = prior / np.maximum(1.0, prior.sum(1, keepdims=True))
    i = np.arange(len(j))
    if gate == "missing":
        return 1 - p[i, j] * (1 - score)
    v = p * weights(locator, 2, 8)
    v[i, j] *= score
    return v.sum(1)


def allocate(prior, j, locator, forecasts):
    require(tuple(forecasts) == KEYS, "Missing opening forecast")
    for gate in GATES:
        for name, value in forecasts.items():
            r = risk(prior, j, locator, value, gate)
            choice = np.argsort(np.argsort(r, kind="stable"), kind="stable")
            for percent in STEPS:
                yield gate, name, percent, choice < len(j) * percent // 100


def record(purchases, leader, forecast, book):
    """Use references after recording all returned choices for each question."""
    use = book.truth[np.arange(book.n), 2 * leader]
    initial = book.score(np.zeros(book.n, np.uint8), 2 * leader)
    short = 1 - initial["f1"]
    f = initial["f1_delta"]
    s = initial["source_delta"]
    late, hard = book.flags[:, 2:].T
    group = np.unique(book.article, return_inverse=True)[1]
    require(
        set(purchases) == {(k, v, z) for k in GATES for v in KEYS for z in STEPS}, "Missing plan"
    )
    table = []
    for (gate, name, percent), skip in purchases.items():
        require(
            skip.dtype == bool
            and skip.shape == (book.n,)
            and skip.sum() == book.n * percent // 100,
            "Wrong subset",
        )
        prediction = forecast[name]
        # 'repair' is a predictor of the positive improvement, not the shortfall.
        # Its error here still measures the common shortfall target.
        err = prediction - short
        for g in range(group.max() + 1):
            ids = group == g
            paid = ids & ~skip
            free = ids & skip
            cond = ids & use
            u = f[free]
            table.append(
                dict(
                    gate=gate,
                    view=name,
                    pct=percent,
                    article=g,
                    n=int(ids.sum()),
                    left=int(free.sum()),
                    reads=8 * int(paid.sum()),
                    tokens=int(book.fees[paid].sum()),
                    n_cond=int(cond.sum()),
                    n_late=int((late & ids).sum()),
                    n_hard=int((hard & ids).sum()),
                    left_late=int((late & free).sum()),
                    left_hard=int((hard & free).sum()),
                    squared=err[cond] @ err[cond],
                    error=err[cond].sum(),
                    f1=u.sum(),
                    source=s[free].sum(),
                    late=f[late & free].sum(),
                    hard=f[hard & free].sum(),
                    positive=np.maximum(0, u).sum(),
                    negative=np.minimum(0, u).sum(),
                )
            )
    return table


def estimate(rows, w):
    def total(k):
        return w @ np.array([float(r[k]) for r in rows])

    n = total("n")
    e = dict(mse=total("squared") / total("n_cond"), bias=total("error") / total("n_cond"))
    for k in ("f1", "source", "late", "hard", "positive", "negative"):
        den = total("n_" + k) if k in ("late", "hard") else n
        require(np.min(den) > 0, "Empty reference group")
        e[k] = total(k) / den
    return e


def analyze(rows, draws=10000, seed=691406):
    groups = 1 + max(int(z["article"]) for z in rows)
    require(
        groups == 48 and len(rows) == len(GATES) * len(KEYS) * len(STEPS) * groups,
        "Unexpected groups",
    )
    w = np.vstack(
        [
            np.ones(groups),
            np.random.default_rng(seed).multinomial(
                groups, np.full(groups, 1 / groups), size=draws
            ),
        ]
    )
    table = []
    diffs = []
    sizes = None
    for gate in GATES:
        for pct in STEPS:
            values = {}
            for name in KEYS:
                selected = [
                    r for r in rows if (r["gate"], r["view"], int(r["pct"])) == (gate, name, pct)
                ]
                require(
                    [int(r["article"]) for r in selected] == list(range(groups)), "Invalid groups"
                )
                counts = {
                    k: sum(int(r[k]) for r in selected)
                    for k in (
                        "n",
                        "n_cond",
                        "n_late",
                        "n_hard",
                        "left",
                        "left_late",
                        "left_hard",
                        "reads",
                        "tokens",
                    )
                }
                common = tuple(counts[k] for k in ("n", "n_cond", "n_late", "n_hard"))
                if sizes is None:
                    sizes = common
                require(
                    sizes == common
                    and counts["left"] == counts["n"] * pct // 100
                    and counts["reads"] == 8 * (counts["n"] - counts["left"]),
                    "Changed population or charges",
                )
                v = estimate(selected, w)
                values[name] = v
                require(
                    np.isfinite(list(v.values())).all()
                    and np.max(np.abs(v["positive"] + v["negative"] - v["f1"])) < 1e-10,
                    "Decomposition",
                )
                row = dict(gate=gate, view=name, pct=pct, **counts)
                for k in METRICS:
                    row[k] = float(v[k][0])
                table.append(row)
            for test, anchor in PAIRS:
                for k in METRICS:
                    if k in ("mse", "bias") and (gate, pct) != ("missing", 25):
                        continue
                    d = values[test][k] - values[anchor][k]
                    a, b = np.quantile(d[1:], [0.025, 0.975])
                    diffs.append(
                        dict(
                            gate=gate,
                            pct=pct,
                            view=test,
                            control=anchor,
                            metric=k,
                            difference=d[0],
                            lo=a,
                            hi=b,
                            draws=draws,
                        )
                    )
    return table, diffs
