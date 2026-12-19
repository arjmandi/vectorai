"""Frozen static model evaluation and paired whole-title contrasts."""

import json

import numpy as np
import pandas as pd

from src.data import RESULTS

from .common import write
from .dictionary_choice import MODES, PLAN, Evaluation, controls, priority
from .hop_data import titles
from .race_panel import display, reference, summarize

METRICS = ("p8", "p32", "w1024", "fraction8")
PAIRS = (
    ("rich", "direct"),
    ("soft_rich", "soft_direct"),
    ("dual", "short"),
    ("soft_dual", "soft_short"),
    ("heat", "topic"),
    ("heat", "step"),
    ("heat", "rotation"),
    ("table", "topic"),
    ("cycles", "rotation"),
    ("rich", "dual"),
    ("short", "topic"),
    ("soft_rich", "rich"),
    ("soft_topic", "topic"),
    ("soft_heat", "heat"),
    ("raw_sse", "raw_shimmer"),
    ("raw_sse", "raw_potion"),
    ("raw_sse", "raw_mrl"),
)


def contrasts(group, earlier):
    interest = [
        "raw_lex",
        "raw_mixture",
        "raw_bm",
        "raw_sse",
        "raw_shimmer",
        "raw_mrl",
        "raw_potion",
        "table",
        "topic",
        "short",
        "direct",
        "rich",
        "heat",
        "step",
        "rotation",
        group["raw"],
        group["direct"],
        group["field"],
        *earlier,
    ]
    who = [group[x] for x in ("winner", "direct", "field")]
    return list(dict.fromkeys([*PAIRS, *((a, b) for a in who for b in interest if a != b)]))


def three_report(rows, controls, comparisons, stem):
    a = pd.DataFrame(rows)
    write(stem + "_books", a.to_dict("records"))
    whole = pd.concat([a, controls], ignore_index=True)
    whole = whole[whole.eligible > 0].copy()
    assert not whole.duplicated(["book", "method"]).any()
    whole["three"] = whole[list(METRICS[:3])].mean(1)
    cols = [*METRICS, "three", "p512", "fraction512", "words8", "used"]
    overview = whole.groupby("method", as_index=False).agg(
        {**{k: "mean" for k in cols}, "book": "count", "eligible": "sum"}
    )
    write(stem, overview.to_dict("records"))
    by = {k: v.sort_values("book").set_index("book") for k, v in whole.groupby("method")}
    deltas = []
    u = np.random.default_rng(413).integers(19, size=(5000, 19))
    for label, ref in comparisons:
        if label not in by or ref not in by or label == ref:
            continue
        x, y = by[label], by[ref]
        assert len(x) == 19 and x.index.equals(y.index) and (x.eligible == y.eligible).all()
        for key in cols:
            z = (x[key] - y[key]).to_numpy()
            if np.isnan(z).any():
                continue
            low, high = np.quantile(z[u].mean(1), [0.025, 0.975])
            remove = (z.sum() - z) / 18.0
            deltas.append(
                dict(
                    method=label,
                    base=ref,
                    metric=key,
                    difference=z.mean(),
                    low=low,
                    high=high,
                    win=(z > 1.0e-12).sum(),
                    tie=(abs(z) <= 1.0e-12).sum(),
                    removed_low=remove.min(),
                    removed_high=remove.max(),
                )
            )
    write(stem + "_diff", deltas)
    return overview


def earlier():
    x = pd.read_csv(RESULTS / "build_live_test_books.csv")
    x["method"] = "prior_" + x["method"]
    return x[["book", "method", "eligible", *METRICS]]


def run():
    plans = json.loads(PLAN.read_bytes())
    short = []
    views = []
    for j in titles("test"):
        p = Evaluation(j)
        for name, ids, logits in controls(j):
            p.assign(ids)
            price = plans["three"]["price"][name]
            values = p.primary(logits, priority(logits, p.cost, price))
            short.append(dict(book=j, method=name, price=price, eligible=p.ev.use.sum(), **values))
            price = plans["views"]["price"][name]
            pr = priority(logits, p.cost, price)
            for mode in MODES:
                views.extend(p.grade(display(pr, p.cost, mode), mode, name))
        print(j, len(views), flush=True)
    old = earlier()
    pairs = contrasts(plans["three"], old.method.unique())
    a = three_report(short, old, pairs, "dictionary_test")
    alt = reference("test", names=("full", "full_large", "quarter_local", "full_blend"))
    pairs = contrasts(plans["views"], alt.method.unique())
    b = summarize(views, "dictionary_views", lambda *args: pairs, (alt,))
    for kind in ("three", "views"):
        print(kind, plans[kind]["winner"], plans[kind]["direct"], plans[kind]["field"])
    print(
        a.sort_values("three", ascending=False).head(12).round(5).to_string(index=False), flush=True
    )
    z = b[(b.subset == "primary") & (b.cap == 0) & (b["mode"] == "single")]
    print(
        z.sort_values("reward", ascending=False).head(9).round(5).to_string(index=False), flush=True
    )


if __name__ == "__main__":
    run()
