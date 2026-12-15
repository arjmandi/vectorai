"""Measure separate controls for query, source and field and recover earlier rivals."""

import json
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

from src.data import OUT, RESULTS

from .common import bootstrap, write
from .fragment_design import FUSION, cache
from .fragment_fit import FIGURES, prediction
from .hop_combined import saved
from .hop_data import titles
from .hop_eval import Evidence, records
from .path_review import VIEWS, aggregate, audit

CHOICE = OUT / "fragment-choice.json"
NO_PAIRS = tuple(x for x in FIGURES if "_" not in x)
SCORES = ("p1", "p3", "p5", "p8", "p16", "p32", "f8", "fraction", "any8", "words8")
PREVIOUS = ("bare", "small_all", "large_all", "large_local", "both_all", "ettin", "ettin400")
OLD_PATHS = (
    "path_16",
    "disorder_28",
    "tree_direct_75",
    "tree",
    "mixed",
    "topic",
    "tree_path_50",
    "tree_disorder_50",
    "adaptive_100",
)


def proposals(j, candidates):
    e = Evidence(*records(j, "volume"))
    out = []
    for name, ids in candidates.items():
        assert ids.shape == (e.n, 512) and (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
        when = np.full(len(e.pairs), 10000)
        if len(e.evid):
            loc = ids[e.rows[e.evid]] == e.addr[:, None]
            np.minimum.at(when, e.evid, np.where(loc.any(1), loc.argmax(1) + 1, 10000))
        last = np.zeros(e.n, int)
        np.maximum.at(last, e.rows, when)
        group = e.subsets("volume") if j != 37 else {}
        group["denominator"] = np.ones(e.n, bool)
        for label in ("primary", "hop4", "distant", "denominator"):
            if label not in group or not group[label].any():
                continue
            use = group[label]
            eligible = e.aligned if j != 37 else np.zeros(e.n, bool)
            for k in (8, 16, 32, 64, 128, 256, 512):
                share = np.bincount(e.rows, weights=(when <= k), minlength=e.n) / e.needed
                out.append(
                    dict(
                        book=j,
                        n=int(use.sum()),
                        subset=label,
                        method=name,
                        k=k,
                        complete=((last <= k) & eligible)[use].mean(),
                        fraction=(share * eligible)[use].mean(),
                    )
                )
    return out


def leaders(frame, names):
    z = frame[(frame.subset == "primary") & frame.method.isin(names)]
    return {
        k: z.sort_values([k, b, "method"], ascending=[False, False, True]).iloc[0].method
        for k, b in [("p8", "fraction"), ("fraction", "p8")]
    }


def select(frame):
    assert set(FIGURES) <= set(frame.method)
    chosen = dict(free=leaders(frame, NO_PAIRS), any=leaders(frame, FIGURES))
    past = pd.read_csv(RESULTS / "path_val.csv")
    chosen["path"] = leaders(past, past.method)
    reviews = pd.read_csv(RESULTS / "volume_review_val.csv")
    r = reviews[(reviews.version == "main") & (reviews.subset == "primary") & reviews.k.isin(VIEWS)]
    z = r.groupby("method", as_index=False)["fraction"].mean()
    z["p8"] = z.method.map(r[r.k == 8].set_index("method").complete)
    chosen["review"] = leaders(z.assign(subset="primary"), z.method)
    if not set(chosen["review"].values()) <= set(PREVIOUS):
        raise ValueError("Need the original review leader in this comparison")
    return chosen


def historic(part, chosen):
    older = pd.read_csv(RESULTS / f"path_{part}_books.csv")
    methods = sorted(set(OLD_PATHS) | set(chosen["path"].values()))
    if not set(methods) <= set(older.method):
        raise ValueError(set(methods) - set(older.method))
    earlier = older[older.method.isin(methods)].copy()
    baseline = pd.read_csv(RESULTS / f"volume_review_{part}.csv")
    rows = []
    for j in titles(part):
        fn = audit(j)
        db = saved("volume", j)
        for name in PREVIOUS:
            rows.extend(fn(name, db["ids"], expit(db[name].astype("d"))))
    rv = pd.DataFrame(rows)
    q = rv[rv.subset == "primary"].groupby("method").mean(numeric_only=True)
    ref = baseline[(baseline.version == "main") & (baseline.subset == "primary")]
    for name in PREVIOUS:
        a = ref[ref.method == (name + "_direct" if name.startswith("ettin") else name)]
        np.testing.assert_allclose(
            q.loc[name, "p8"], a[a.k == 8].complete.iloc[0], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            q.loc[name, "fraction"], a[a.k.isin(VIEWS)].fraction.mean(), rtol=0, atol=1e-12
        )
    return pd.concat([earlier, rv], ignore_index=True)


def differences(frame, comparisons):
    out = []
    for label in ("primary", "hop4", "distant", "denominator", "corrected"):
        a = frame[frame.subset == label]
        lookup = {k: b.sort_values("book") for k, b in a.groupby("method")}
        for name, other in sorted(set(comparisons)):
            if name == other:
                continue
            x, y = lookup[name], lookup[other]
            np.testing.assert_array_equal(x[["book", "n"]], y[["book", "n"]])
            ids = x.book.to_numpy()
            groups = np.where(ids == 37, 35, ids)
            for key in (
                ("p1", "p8", "p32", "fraction", "words8")
                if label == "primary"
                else ("p8", "p32", "fraction")
            ):
                delta = x[key].to_numpy() - y[key].to_numpy()
                m, lo, hi = bootstrap(delta, groups, n=5000)
                out.append(
                    dict(
                        method=name,
                        control=other,
                        subset=label,
                        measure=key,
                        books=len(ids),
                        clusters=len(set(groups)),
                        n=int(x.n.sum()),
                        mean=x[key].mean(),
                        other=y[key].mean(),
                        delta=m,
                        lo=lo,
                        hi=hi,
                    )
                )
    return out


def contrasts(chosen):
    benchmarks = (*PREVIOUS, *OLD_PATHS, *chosen["path"].values(), *chosen["review"].values())
    specific = [
        ("start", "old"),
        ("query", "start"),
        ("doc", "start"),
        ("parts", "start"),
        ("parts", "query"),
        ("parts", "doc"),
        ("full", "parts"),
        ("full_both", "parts_both"),
        ("parts_both", "start_both"),
    ]
    for tag in ("", "_small", "_large", "_both"):
        specific.append(("full" + tag, "start" + tag))
        if tag:
            specific.extend((x + tag, x) for x in ("full", "start"))
    for name in (*chosen["free"].values(), *chosen["any"].values(), "full", "full_both"):
        specific.extend((name, k) for k in (*benchmarks, *FIGURES))
    return specific


def summarize(roll):
    by = roll.groupby(["subset", "method", "k"], as_index=False)
    return by.agg(
        books=("book", "size"),
        n=("n", "sum"),
        complete=("complete", "mean"),
        fraction=("fraction", "mean"),
    )


def run(part):
    if part not in ("val", "test"):
        raise ValueError("Check phase")
    all_rows = []
    recall = []
    for j in titles(part):
        with np.load(cache(j)) as f:
            ids, expand = f["ids"], f["expanded"]
        options = dict(mixed=ids)
        for i, v in enumerate(FUSION):
            options["broad" if v is None else f"add_{v}"] = expand[:, i]
        recall.extend(proposals(j, options))
        measure = audit(j)
        for name in FIGURES:
            x = np.load(prediction(name, j))
            all_rows.extend(measure(name, ids, expit(x.astype("d"))))
    new = pd.DataFrame(all_rows)
    scores = aggregate(new)
    if part == "val":
        choice = select(scores)
        CHOICE.write_text(json.dumps(choice, indent=2) + "\n")
    else:
        choice = json.loads(CHOICE.read_text())
    print(choice, flush=True)
    combined = pd.concat([new, historic(part, choice)], ignore_index=True)
    table = aggregate(combined)
    print(
        table[table.subset == "primary"]
        .sort_values("p8", ascending=False)[["method", "p8", "fraction", "p32", "words8"]]
        .to_string(index=False),
        flush=True,
    )
    tag = f"fragment_{part}"
    cols = ["method", "subset", "n", *SCORES]
    combined[["book", *cols]].to_csv(RESULTS / f"{tag}_books.csv", index=False)
    table[["books", *cols]].to_csv(RESULTS / f"{tag}.csv", index=False)
    raw = pd.DataFrame(recall)
    raw.to_csv(RESULTS / f"{tag}_recall_books.csv", index=False)
    summarize(raw).to_csv(RESULTS / f"{tag}_recall.csv", index=False)
    write(f"{tag}_diff", differences(combined, contrasts(choice)))


if __name__ == "__main__":
    run(sys.argv[1])
