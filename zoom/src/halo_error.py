"""Separate cost of choosing the initial paragraph from cost of returning its words."""

import numpy as np

from .beacon import require
from .halo_grade import STEPS

CHOICES = ("first", "local", "flow", "union", "common", "oracle")
VIEWS = ("word", "times", "rates", "joined")
CUT = (*STEPS, 100)
FIELDS = (
    "loss",
    "gain",
    "same_loss",
    "other_loss",
    "wrong_loss",
    "same_gain",
    "other_gain",
    "wrong_gain",
    *CHOICES,
)


def spans(a, b, c):
    require(
        a.shape == b.shape == c.shape
        and a.ndim == 2
        and a.shape[1] == 2
        and all(
            v.dtype.kind in "iu" and np.all(v[:, 0] < v[:, 1]) and v.min() >= 0 for v in (a, b, c)
        ),
        "Invalid spans",
    )
    lo = np.minimum(a, c)
    hi = np.maximum(a, c)
    cover = np.column_stack((lo[:, 0], hi[:, 1]))
    meet = np.column_stack((hi[:, 0], lo[:, 1]))
    out = np.where((meet[:, 0] < meet[:, 1])[:, None], meet, a)
    return np.stack((a, b, c, cover, out), 1)


def record(chosen, book, leader, quality):
    i = np.arange(book.n)
    correct = book.truth[i, 2 * leader]
    right = correct & (leader == book.winner)
    elsewhere = correct & (leader != book.winner)
    wrong = ~correct
    require(
        quality.shape == (book.n, len(CHOICES) - 1)
        and np.isfinite(quality).all()
        and quality.min() >= 0
        and quality.max() <= 1
        and np.array_equal(quality[:, 0].astype("f").astype(float), book.quality[i, 2 * leader]),
        "Different initial score",
    )
    values = np.column_stack((quality, quality.max(1))) - book.quality[i, 2 * book.winner + 1, None]
    minus = np.minimum(0, values[:, 0])
    plus = np.maximum(0, values[:, 0])
    strata = (right, elsewhere, wrong)
    group = np.unique(book.article, return_inverse=True)[1]
    out = []
    for name in VIEWS:
        for pct in CUT:
            keep = chosen[name, pct] if pct < 100 else np.ones(book.n, bool)
            require(
                keep.dtype == bool and keep.sum() == pct * book.n // 100,
                "Wrong number of questions",
            )
            for g in range(group.max() + 1):
                take = keep & (group == g)
                numbers = (take.sum(), *(np.sum(take & v) for v in strata))
                total = [
                    minus[take].sum(),
                    plus[take].sum(),
                    *(z[take & v].sum() for z in (minus, plus) for v in strata),
                    *values[take].sum(0),
                ]
                out.append(
                    dict(
                        view=name,
                        pct=pct,
                        article=g,
                        n=int(np.sum(group == g)),
                        selected=numbers[0],
                        same=numbers[1],
                        other=numbers[2],
                        wrong=numbers[3],
                        **dict(zip(FIELDS, total, strict=True)),
                    )
                )
    return out


def evaluate(rows, draws=10000, seed=189103):
    ng = 1 + max(int(z["article"]) for z in rows)
    require(ng == 48 and len(rows) == len(CUT) * len(VIEWS) * ng, "Missing totals")
    weights = np.vstack(
        [np.ones(ng), np.random.default_rng(seed).multinomial(ng, np.full(ng, 1 / ng), size=draws)]
    )
    table = []
    diffs = []
    for v in VIEWS:
        for p in CUT:
            z = [r for r in rows if r["view"] == v and int(r["pct"]) == p]
            require([int(r["article"]) for r in z] == list(range(ng)), "Missing articles")
            sizes = {
                k: sum(int(r[k]) for r in z) for k in ("n", "selected", "same", "other", "wrong")
            }
            require(
                sizes["selected"]
                == sizes["same"] + sizes["other"] + sizes["wrong"]
                == p * sizes["n"] // 100
                and sizes["n"] == 3072,
                "Missing labels",
            )
            for r in z:
                require(
                    abs(float(r["loss"]) + float(r["gain"]) - float(r["first"])) < 1e-10
                    and all(
                        abs(
                            sum(float(r[g + "_" + k]) for g in ("same", "other", "wrong"))
                            - float(r[k])
                        )
                        < 1e-10
                        for k in ("gain", "loss")
                    )
                    and float(r["oracle"]) + 1e-10 >= max(float(r[k]) for k in CHOICES[:-1]),
                    "Nonadditive or impossible change",
                )
            n = weights @ np.array([int(r["n"]) for r in z])
            values = {k: (weights @ np.array([float(r[k]) for r in z])) / n for k in FIELDS}
            table.append(dict(view=v, pct=p, **sizes, **{k: x[0] for k, x in values.items()}))
            for k in CHOICES[1:]:
                d = values[k] - values["first"]
                lo, hi = np.quantile(d[1:], [0.025, 0.975])
                diffs.append(
                    dict(view=v, pct=p, choice=k, difference=d[0], lo=lo, hi=hi, draws=draws)
                )
    return table, diffs
