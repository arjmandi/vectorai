"""Verify the development gain under actual reading costs and a harder price baseline."""

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from src.data import OUT, RESULTS
from src.reading_budget import log_wait
from src.reading_pack import best, fill

from .common import bootstrap, write
from .completion_eval import Reader, rank
from .fragment_design import cache
from .fragment_fit import CROSS, FIGURES, prediction
from .hop_combined import saved
from .hop_data import titles
from .hop_eval import Evidence, records
from .word_limits import full_labels

CAPS = (512, 1024, 1536)
OLD = (
    "both_all",
    "large_all",
    "ettin",
    "ettin400",
    "small_all",
    "both_bound",
    "large_bound",
    "small_bound",
)
SELECTION = OUT / "completion-words.json"
MEASURES = ("full", "fraction", "any", "words", "shown", "empty")
PRIOR = "both_all/prefix_0.75"


def readers(j):
    old = saved("volume", j)
    for name in OLD:
        yield "earlier", name, old["ids"], old[name].astype("d")
    with np.load(cache(j)) as f:
        ids = f["ids"]
    for name in FIGURES:
        yield (
            ("cheap" if "_" not in name else "reviewed"),
            name,
            ids,
            np.load(prediction(name, j)).astype("d"),
        )
    for name in CROSS:
        r = Reader(name)
        data = r.inputs(j)
        law = r.forecast(data, r.counts(data[1]))
        for category, v in [("share", law.share), ("included", law.hit)]:
            yield (
                ("mixture_paid" if name.endswith("_both") else "mixture_free"),
                name + "_" + category,
                ids,
                logit(np.clip(v, 1e-18, 1 - 1e-15)),
            )


def policies(u, c, cap):
    wait = log_wait(c, 1024)
    prob = expit(u)
    initial = {"direct": u, "odds": u - np.log(c), "probability": -np.logaddexp(0, -u) - np.log(c)}
    for t in (0.25, 0.5, 0.75, 1, 1.5, 2):
        initial[str(t)] = u / t - wait
    for name, m in initial.items():
        order = rank(m)
        for label, skip in (("prefix", False), ("fill", True)):
            yield f"{label}_{name}", fill(order, c, cap, skip), None
    mask, info = best(prob, c, cap)
    yield "knapsack", mask, info


def book(j):
    # Costs and addresses are supplied to the reader. Each completed decision is scored separately.
    x, y = records(j, "volume")
    meta = Evidence(x, y)
    truth = full_labels(x, y)
    rows = []
    work = []
    for group, name, ids, u in readers(j):
        c = truth["words"][ids].astype("i")
        mask = truth["hits"][np.arange(len(ids))[:, None], ids]
        assert len(u) == len(ids) == meta.n
        for cap in CAPS:
            for label, take, info in policies(u, c, cap):
                name1 = name + "/" + label
                if info is not None:
                    work.append(
                        dict(
                            book=j,
                            n=len(ids),
                            key=name,
                            cap=cap,
                            slots=ids.shape[1],
                            **{k: v.mean() for k, v in info.items()},
                        )
                    )
                count = np.bitwise_count(np.bitwise_or.reduce(take * mask, axis=1))
                amount = (take * c).sum(1)
                assert amount.max() <= cap
                metrics = dict(
                    full=count == meta.needed,
                    fraction=count / meta.needed,
                    any=count > 0,
                    words=amount,
                    shown=take.sum(1),
                    empty=amount == 0,
                )
                for sub, sel in (
                    ("primary", meta.aligned),
                    ("hop4", meta.aligned & (meta.hops == 4)),
                ):
                    if not sel.any():
                        continue
                    rows.append(
                        dict(
                            book=j,
                            n=int(sel.sum()),
                            family=group,
                            key=name,
                            method=name1,
                            subset=sub,
                            cap=cap,
                            **{k: v[sel].mean() for k, v in metrics.items()},
                        )
                    )
    return rows, work


def combine(table):
    return (
        table.groupby(["subset", "cap", "family", "key", "method"], as_index=False)
        .agg({**{k: "mean" for k in MEASURES}, "book": "size", "n": "sum"})
        .rename(columns={"book": "books"})
    )


def winner(d, k):
    b = "fraction" if k == "full" else "full"
    return d.sort_values([k, b, "method"], ascending=[False, False, True]).iloc[0].method


def select(table):
    d = table[(table.subset == "primary") & (table.cap == 1024)]
    group = {
        k: {"full": winner(v, "full"), "fraction": winner(v, "fraction")}
        for k, v in d.groupby("family")
    }
    per_source = {
        k: {"full": winner(v, "full"), "fraction": winner(v, "fraction")}
        for k, v in d.groupby("key")
    }
    for label, series in [
        ("new", ["cheap", "reviewed", "mixture_free", "mixture_paid"]),
        ("unreviewed", ["cheap", "mixture_free"]),
    ]:
        group[label] = {k: winner(d[d.family.isin(series)], k) for k in ("full", "fraction")}
    return dict(pick=group, controls=per_source)


def differences(a, choice):
    diff = []
    picks, heads = choice["pick"], choice["controls"]
    old = [
        "both_all/prefix_direct",
        "large_all/prefix_direct",
        "both_all/knapsack",
        "large_all/knapsack",
        PRIOR,
    ]
    contrast = set()
    for k in ("full", "fraction"):
        refs = [*old, *[v[k] for v in picks.values()]]
        for x in picks.values():
            contrast.update((x[k], v) for v in refs if x[k] != v)
        for x in ("full", "full_both", "full_large", "parts_both"):
            for z in ("prefix_direct", "fill_direct", "knapsack"):
                for y in ("both_all", "large_all", "start", "start_both"):
                    contrast.add((x + "/" + z, y + "/" + z))
            for y in ("both_all", "large_all", "start", "start_both"):
                contrast.add((heads[x][k], heads[y][k]))
    for (sub, cap), panel in a.groupby(["subset", "cap"]):
        piv = panel.pivot(index="book", columns="method", values=list(MEASURES))
        for x, y in sorted(contrast):
            for k in ("full", "fraction", "words") if sub == "primary" else ("full",):
                delta = piv[k, x].to_numpy() - piv[k, y].to_numpy()
                m, lo, hi = bootstrap(delta, piv.index.to_numpy(), 5000)
                diff.append(
                    dict(
                        method=x,
                        control=y,
                        subset=sub,
                        cap=cap,
                        measure=k,
                        books=len(delta),
                        mean=piv[k, x].mean(),
                        other=piv[k, y].mean(),
                        delta=m,
                        lo=lo,
                        hi=hi,
                    )
                )
    return diff


def run(part):
    if part not in ("val", "test"):
        raise ValueError("Check phase")
    log = []
    clock = time.perf_counter()
    timing = []
    for j in titles(part):
        if j == 37:
            continue
        row, bill = book(j)
        timing.extend(bill)
        log.extend(row)
        print(part, j, len(row), round(time.perf_counter() - clock, 2), flush=True)
    records = pd.DataFrame(log)
    old = pd.read_csv(RESULTS / f"volume_limits_heavy_{part}_books.csv")
    mask = (records.subset == "primary") & (records.cap == 1024) & (records.method == PRIOR)
    old = old[old.method == "both_all_complete_0.75"].sort_values("book")
    current = records[mask].sort_values("book")
    for k in ["book", "n", *MEASURES]:
        np.testing.assert_allclose(current[k], old[k], atol=1e-11, rtol=0)
    table = combine(records)
    if part == "val":
        choice = select(table)
        SELECTION.write_text(json.dumps(choice, indent=2) + "\n")
    else:
        choice = json.loads(SELECTION.read_text())
    selected = sorted(
        set([v[k] for v in choice["pick"].values() for k in ("full", "fraction")] + [PRIOR])
    )
    view = table[(table.subset == "primary") & (table.cap == 1024) & table.method.isin(selected)]
    print(
        view[["method", "full", "fraction", "words", "shown", "empty"]]
        .sort_values("full", ascending=False)
        .to_string(index=False),
        flush=True,
    )
    tag = f"completion_words_{part}"
    table.to_csv(RESULTS / f"{tag}.csv", index=False)
    records.to_csv(RESULTS / f"{tag}_books.csv", index=False)
    write(f"{tag}_pack", timing)
    write(f"{tag}_diff", differences(records, choice))


if __name__ == "__main__":
    run(sys.argv[1])
