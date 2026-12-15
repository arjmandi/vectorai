"""Conditional materialization with common starting prices. Validation and independent labels."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.acquire_plan import MODES, WIDTH, Offers, fees
from src.acquire_rank import EXPERTS
from src.data import OUT, RESULTS
from src.native import extension
from src.price_path import quantize
from src.whole_rank import intercept

from .acquire_fit import path
from .common import bootstrap, write
from .hop_data import titles
from .hop_eval import Evidence
from .volume_data import full, gold

CHOICE = OUT / "acquire_choice.json"
METRICS = ["p8", "p32", "w1024"]
FAMILIES = ("local", "one", "batch", "queue")


def names(family):
    if family == "local":
        return ("uniform",)
    if family == "one":
        return ("uniform", "upside")
    return MODES


def inventory(part):
    yield "lex", "all", "none", 0
    for kind in EXPERTS:
        yield kind, "all", "none", 0
        for family in FAMILIES:
            for method in names(family):
                for width in WIDTH:
                    yield kind, family, method, width


class Measure:
    def __init__(self, j):
        ev = Evidence(full(j), gold(j))
        self.needed = ev.needed
        self.use = ev.aligned & (j != 37)
        self.lengths = np.r_[ev.lengths, 0]
        self.mask = np.zeros((ev.n, len(self.lengths)), dtype=np.uint8)
        row = ev.rows[ev.evid]
        bit = ev.evid - np.r_[0, ev.needed.cumsum()[:-1]][row]
        np.bitwise_or.at(self.mask, (row, ev.addr), np.left_shift(1, bit).astype("u1"))
        self.ids = np.arange(ev.n)[:, None]

    def metrics(self, a, b):
        marks = self.mask[self.ids, a]
        short = np.bitwise_count(np.bitwise_or.reduce(marks[:, :8], axis=1))
        long = np.bitwise_count(np.bitwise_or.reduce(marks, axis=1))
        used = (self.lengths[b].cumsum(1) <= 1024) & (b >= 0)
        priced = np.bitwise_count(np.bitwise_or.reduce(self.mask[self.ids, b] * used, axis=1))
        return dict(
            p8=short == self.needed,
            p32=long == self.needed,
            w1024=priced == self.needed,
            any8=short > 0,
            fraction8=short / self.needed,
            words8=self.lengths[a[:, :8]].sum(1),
            used=used.sum(1),
            under=(a >= 0).sum(1) < 32,
        )

    def evaluate(self, a, b):
        table = self.metrics(a, b)
        return {k: x[self.use].mean() if self.use.any() else np.nan for k, x in table.items()}


def identifier(kind, family, method, width, rule):
    return kind if family == "all" else f"{kind}_{family}_{method}_{width}_{rule}"


def book(j, part):
    with np.load(path(j)) as f:
        d = dict(f)
    ev = Measure(j)
    menu = Offers(d["lex"], d["anchor"])
    n, m = menu.p.shape
    blocks = dict(one=1, batch=16, queue=n, local=0)
    scores = {k: intercept(d[k]) for k in ("lex", *EXPERTS)}
    cost = quantize(np.log(d["sizes"]))
    q = fees(d["densefee"], "both").sum()
    assert np.array_equal(d["sizes"], ev.lengths[:-1])
    for kind, family, method, width in inventory(part):
        rates = fees(d["densefee"], kind if kind != "lex" else "both")
        if family == "all":
            paid = np.full((n, m), kind != "lex", bool)
        else:
            paid = menu.execute(rates, method, width, blocks[family])
            assert np.take_along_axis(paid, d["anchor"], axis=1).all()
        bought = np.any(paid, axis=0)
        mask = paid.sum(0)
        charge = rates @ bought
        top = extension("acquire").order(scores["lex"], scores[kind], cost, paid)
        for h, rule in enumerate(("fallback", "restrict")):
            if family == "all" and h:
                continue
            label = identifier(kind, family, method, width, rule)
            yield dict(
                book=j,
                name=label,
                kind=kind,
                family=family,
                method=method,
                width=width,
                rule=rule,
                n=n,
                eligible=int(ev.use.sum()),
                build=int(bought.sum()),
                docs=m,
                price=int(charge),
                full=int(q),
                fraction=charge / q,
                dense=(d["densefee"] @ bought if kind in ("dense", "both") else 0),
                late=(fees(d["densefee"], "late") @ bought if kind in ("late", "both") else 0),
                retained=(d["latefee"] @ bought if kind in ("late", "both") else 0),
                uses=int(mask.sum()),
                maxsim=(d["latefee"] @ mask if kind in ("late", "both") else 0),
                **ev.evaluate(top[2 * h], top[2 * h + 1]),
            )


def prior(part):
    d = pd.read_csv(RESULTS / f"guide_{part}_by_book.csv")
    v = d.loc[(d.subset == "primary") & d.method.isin(["full", "r1", "old_topic", "prefix_96"])]
    return v.set_index(["method", "book"])[METRICS].sort_index()


def calculate(name, data):
    sample = data.groupby("name", sort=False)
    means = sample[[*METRICS, "any8", "fraction8", "words8", "used", "under"]].mean()
    total = sample[
        [
            "price",
            "full",
            "build",
            "docs",
            "uses",
            "dense",
            "late",
            "maxsim",
            "retained",
            "n",
            "eligible",
        ]
    ].sum()
    keys = sample[["kind", "family", "method", "width", "rule"]].first()
    combined = keys.join(means).join(total)
    combined["share"] = combined.price / combined.full
    combined["avg"] = combined[METRICS].mean(1)
    combined["score_doc"] = combined.maxsim / combined.n
    combined["books"] = sample.book.count()
    combined.to_csv(RESULTS / (name + ".csv"))
    return combined


def select(df, part):
    floor = prior(part).loc["full"].mean() - 0.01
    eligible = df[METRICS].ge(floor, axis=1).all(axis=1)
    half = df.share <= 0.50
    record = {}
    for group in (
        "any",
        "batch",
        "local",
        "one",
        "queue",
        "uniform",
        "upside",
        "dense",
        "late",
        "both",
    ):
        if group == "any":
            keep = pd.Series(True, index=df.index)
        elif group in FAMILIES:
            keep = df.family == group
        elif group in EXPERTS:
            keep = df.kind == group
        else:
            keep = (df.method == group) & (df.family == "batch")
        pool = df.loc[eligible & keep]
        value = pool.sort_values(["share", "avg"], ascending=[True, False])
        cheap = df[half & keep].sort_values(["avg", "share"], ascending=[False, True])
        record[group] = dict(
            near=(value.index[0] if len(value) else None),
            half=(cheap.index[0] if len(cheap) else None),
        )
    primary = record["batch"]["near"]
    if not primary or df.loc[primary, "share"] >= 1:
        primary = record["batch"]["half"]
    return dict(primary=primary, floor=floor.to_dict(), choices=record)


def compare(name, df, table, cfg, part):
    old = prior(part)
    oldnames = list(old.index.get_level_values(0).unique())
    choices = sorted({x for row in cfg["choices"].values() for x in row.values() if x})
    refs = ["lex", "late", "dense", "both", *choices]
    useful = table[(table.book != 37) & table.name.isin(set(refs))].set_index(["name", "book"])[
        METRICS
    ]
    output = []
    for a in choices:
        u = useful.loc[a].sort_index()
        for b in [*refs, *oldnames]:
            if b == a:
                continue
            v = old.loc[b].sort_index() if b in oldnames else useful.loc[b].sort_index()
            assert np.array_equal(u.index, v.index)
            for key in METRICS:
                y = (u[key] - v[key]).to_numpy()
                z, lo, hi = bootstrap(y, u.index.to_numpy(), n=5000)
                output.append(
                    dict(method=a, ref=b, metric=key, books=len(u), delta=z, lo=lo, hi=hi)
                )
    write(name + "_diff", output)
    selected = df.loc[list(dict.fromkeys([cfg["primary"], *choices, *refs]))]
    selected.to_csv(RESULTS / (name + "_selected.csv"))


def run(part):
    t = time.perf_counter()
    name = f"acquire_{part}"
    rows = []
    for j in titles(part):
        rows.extend(book(j, part))
        print(j, len(rows), round(time.perf_counter() - t, 1), flush=True)
    write(name + "_books", rows)
    data = pd.DataFrame(rows)
    df = calculate(name, data)
    if part == "val":
        cfg = select(df, part)
        CHOICE.write_text(json.dumps(cfg, indent=2) + "\n")
    else:
        cfg = json.loads(CHOICE.read_text())
    print(cfg, flush=True)
    compare(name, df, data, cfg, part)
    print(df.loc[["lex", *EXPERTS, cfg["primary"]], ["share", *METRICS, "avg"]], flush=True)


if __name__ == "__main__":
    for part in sys.argv[1:]:
        run(part)
