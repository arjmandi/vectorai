"""Title-paired estimates for fresh generation and a length-matched sham condition."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS

from .brief_data import TAGS
from .brief_grade import grade
from .common import write
from .turn_meaning import AXES

TOP = ("brief1536", "original1536", "brief256", "sham")
FIRST = tuple((TOP[0], x) for x in TOP[1:])
EXTRA = (
    ("original1536", "original256"),
    ("brief256", "original256"),
    ("brief512", "brief256"),
    ("brief1024", "brief256"),
    ("anchor", "brief1536"),
    ("sham", "brief256"),
)
COST = {"total_prefill", "total_seconds", "total_generated", "seconds", "first", "warm", "cold"}
FIELDS = (
    "f1",
    "em",
    "joint",
    "abstain",
    "cosine",
    *AXES,
    "length",
    "limited",
    "fraction",
    "complete",
    "words",
    "paragraphs",
    "ref_words",
    "span_exact",
    "best_span",
    "best_bag",
    "coverage",
    "seconds",
    "first",
    "generated",
    "total_seconds",
    "total_first",
    "total_prepare",
    "total_generated",
    "total_prefill",
    "warm",
    "cold",
)


def subsets(d):
    x = d[d.method == "brief256"].set_index("item")
    z = d[d.method == "brief1536"].set_index("item").loc[x.index]
    assert (x.complete <= z.complete).all() and (x.fraction <= z.fraction).all()
    return dict(
        all=x.index,
        gained=x.index[x.complete < z.complete],
        always=x.index[x.complete == 1],
        never=x.index[z.complete == 0],
        **{f"hop{i}": x.index[x.hop == i] for i in range(1, 5)},
    )


def pair(d, unit, rep, indices, items, method, baseline, shared):
    a = items[method].loc[indices]
    b = items[baseline].loc[indices]
    extra = method == "brief1536" and baseline == "brief256" and not shared
    if shared:
        which = (a.abstain == 0) & (b.abstain == 0)
        a, b = a.loc[which], b.loc[which]
    if not len(a):
        return []
    assert (a.book == b.book).all()
    slots = np.searchsorted(unit, a.book)
    agg = np.eye(len(unit))[slots].T
    weights = rep @ agg.sum(1)
    ix = weights > 0
    count = weights[ix, None]
    draws = rep[ix]
    is_primary = (method, baseline) in FIRST and d == "all" and not shared
    rows = []
    for diff in [False, True] if extra else [False]:
        y = a[list(FIELDS)].to_numpy(float)
        x = b[list(FIELDS)].to_numpy(float)
        if diff:
            y = y - x
            x = items["original1536"].loc[indices, list(FIELDS)].to_numpy(float) - items[
                "original256"
            ].loc[indices, list(FIELDS)].to_numpy(float)
        u, v = draws @ (agg @ y), draws @ (agg @ x)
        delta = (u - v) / count
        pooled = (y - x).mean(0)
        lower, upper, adjlo, adjhi = np.quantile(
            delta, [0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3], axis=0
        )
        for k, m in enumerate(FIELDS):
            r = dict(
                group=d,
                shared=shared,
                method=method if not diff else "brief_gain",
                base=baseline if not diff else "original_gain",
                metric=m,
                n=len(a),
                titles=a.book.nunique(),
                resamples=len(draws),
                primary=bool(is_primary and m == "f1" and not diff),
                mean=y[:, k].mean(),
                control=x[:, k].mean(),
                diff=pooled[k],
                lo=lower[k],
                hi=upper[k],
                adjusted_lo=adjlo[k],
                adjusted_hi=adjhi[k],
                higher=(y[:, k] > x[:, k] + 1e-8).sum(),
                lower=(y[:, k] < x[:, k] - 1e-8).sum(),
                ratio=np.nan,
                ratio_lo=np.nan,
                ratio_hi=np.nan,
            )
            if (
                not diff
                and m in COST
                and (u[:, k] > 0).all()
                and method.startswith(("brief", "original"))
                and baseline.startswith(("brief", "original"))
            ):
                lo, hi = np.quantile(v[:, k] / u[:, k], [0.025, 0.975])
                r.update(ratio=x[:, k].sum() / y[:, k].sum(), ratio_lo=lo, ratio_hi=hi)
            rows.append(r)
    return rows


def estimates(data, prefix, practice=False):
    items = {label: v.set_index("item") for label, v in data.groupby("method")}
    titles = np.sort(data.book.unique())
    assert len(items) == 10 and (len(titles) == 19 or prefix == "bookpilot")
    assert not data[list(FIELDS)].isna().any().any()
    weights = np.random.default_rng(5531).multinomial(
        len(titles), np.full(len(titles), 1 / len(titles)), size=10000 if not practice else 47
    )
    out = []
    comparison = []
    for name, q in subsets(data).items():
        if not len(q):
            continue
        for k, f in items.items():
            r = f.loc[q]
            out.append(
                dict(
                    group=name,
                    method=k,
                    n=len(q),
                    titles=r.book.nunique(),
                    **r[list(FIELDS)].mean().to_dict(),
                )
            )
        for k, b in (*FIRST, *EXTRA):
            for both in (True, False) if name == "all" else (False,):
                comparison.extend(pair(name, titles, weights, q, items, k, b, both))
    primary = [r for r in comparison if r["primary"]]
    assert len(primary) == 3
    if not practice:
        write("brief_" + prefix, out)
        write("brief_" + prefix + "_diff", comparison)
        data.groupby(["book", "method"])[list(FIELDS)].mean().reset_index().to_csv(
            RESULTS / f"brief_{prefix}_titles.csv", index=False
        )
    print(prefix, len(data), len(comparison), [round(x["diff"], 5) for x in primary], flush=True)


def run(phase):
    if phase == "check":
        for task in ("bookpilot", "book4"):
            frame = grade(task, practice=True)
            estimates(frame, task, True)
        return
    if phase not in TAGS:
        raise ValueError(phase)

    def table(tag):
        return pd.read_csv(RESULTS / f"brief_{tag}_items.csv")

    d = table(phase)
    assert len(d) == (40 if phase == "bookpilot" else 760)
    estimates(d, phase)
    if phase == "book6":
        all_items = pd.concat([table(k) for k in TAGS[1:]], ignore_index=True)
        assert len(all_items) == 2280 and all_items["item"].nunique() == 228
        estimates(all_items, "all")


if __name__ == "__main__":
    run(sys.argv[1])
