"""Read qrels only after the benchmark, contrasts and model roster are frozen."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.nano_order import NAMES, measure, rerank

from .common import write
from .nano_data import DOMAINS, load
from .nano_rank import save
from .nano_review import READERS, WIDTHS, path

BASES = (
    "supplied",
    "lexical",
    "sse",
    "shimmer",
    "bekko",
    "bge",
    "raw",
    "static",
    "hybrid",
    "combined_direct",
    "combined_distance",
    "together_direct",
    "static_direct",
    "hybrid_direct",
)
PRIMARY = {"combined_direct", "combined_distance"}


def name(key, w):
    return key + "_review" + str(w)


def group(task, review):
    b = load(task)
    truth = b.labels()
    keep = np.array([i for i, t in enumerate(truth) if t], dtype=int)
    short = [truth[i] for i in keep]
    with np.load(save(task)) as f:
        ids = {k: f[k] for k in f}
    if review:
        for key in READERS:
            with np.load(path(task, key)) as f:
                assert np.array_equal(f["ids"], ids[key][:, : max(WIDTHS)])
                for w in WIDTHS:
                    ids[name(key, w)] = rerank(ids[key], f["logits"][:, :w])
    out = {k: measure(z[keep], short) for k, z in ids.items()}
    row = dict(
        task=task,
        n=len(keep),
        excluded=len(truth) - len(keep),
        labels=sum(map(len, short)),
        max_labels=max(map(len, short)),
        relevant_empty=sum(not b.corpus[j].strip() for r in short for j in r),
    )
    return out, row


def bootstrap(tasks, draws=5000, seed=91921):
    rng = np.random.default_rng(seed)
    n = len(tasks)
    outer = np.stack([m.mean(0) for m in tasks])
    task = rng.multinomial(n, np.full(n, 1 / n), size=draws) / n
    outcomes = task @ outer
    inner = np.zeros_like(outcomes)
    for x in tasks:
        m = len(x)
        weight = rng.multinomial(m, np.full(m, 1 / m), size=draws)
        inner += weight @ x / (n * m)
    loo = (outer.sum(0) - outer) / (n - 1)
    return outer.mean(0), outcomes, inner, loo


def contrasts(keys, values, refs):
    ix = {k: i for i, k in enumerate(keys)}
    result = []
    mean, a, b, loo = bootstrap([v.reshape(len(v), -1) for v in values])
    macro = mean.reshape(len(keys), -1)
    scores = [x.reshape(len(x), len(keys), -1) for x in (a, b, loo)]
    for base in refs:
        j = ix[base]
        pos = [i for i in range(len(keys)) if i != j]
        delta = macro[pos] - macro[j]
        lower, upper, drop = scores

        def interval(s, pos=pos, j=j):
            return np.quantile(s[:, pos] - s[:, j : j + 1], [0.0125, 0.025, 0.975, 0.9875], axis=0)

        t, q = interval(lower), interval(upper)
        leave = drop[:, pos] - drop[:, j : j + 1]
        m, M = leave.min(0), leave.max(0)
        for u, i in enumerate(pos):
            for r, key in enumerate(NAMES):
                result.append(
                    dict(
                        method=keys[i],
                        base=base,
                        metric=key,
                        delta=delta[u, r],
                        primary=int(
                            keys[i] == "combined_pairs" and base in PRIMARY and key == "ndcg10"
                        ),
                        lo=t[1, u, r],
                        hi=t[2, u, r],
                        adj_lo=t[0, u, r],
                        adj_hi=t[3, u, r],
                        qlo=q[1, u, r],
                        qhi=q[2, u, r],
                        qadj_lo=q[0, u, r],
                        qadj_hi=q[3, u, r],
                        drop_lo=m[u, r],
                        drop_hi=M[u, r],
                    )
                )
    return result


def summarize(sets, refs, prefix):
    keys = list(sets[0])
    assert len(DOMAINS) == len(sets) == 13 and all(list(d) == keys for d in sets)
    values = [np.stack(list(d.values()), axis=1) for d in sets]
    all_tasks = np.stack([v.mean(0) for v in values])
    total = np.concatenate(values, axis=0)
    scores = []

    def record(task, n, x):
        for k, r in zip(keys, x, strict=True):
            scores.append(dict(task=task, method=k, n=n, **dict(zip(NAMES, r, strict=True))))

    record("macro", len(total), all_tasks.mean(0))
    record("pooled", len(total), total.mean(0))
    for k, y, z in zip(DOMAINS, values, all_tasks, strict=True):
        record(k, len(y), z)
    write(prefix, scores)
    write(prefix + "_diff", contrasts(keys, values, refs))


def ledger(review):
    df = pd.read_csv(RESULTS / "nano_ledger.csv")
    df["search"] = df["query"] + df["rank"]
    out = df.groupby("model")[["build", "query", "rank", "search", "mem"]].sum()
    out["load"] = df.groupby("model")["load"].first()
    out.loc["supplied", :] = np.nan
    if review:
        extra = pd.read_csv(RESULTS / "nano_review.csv")
        assert len(extra) == len(READERS) * len(DOMAINS)
        for k in READERS:
            x = extra[extra.model == k]
            z = out.loc[k].copy()
            z["rank"] += x["encode"].sum() + x.forward.sum()
            z["search"] = z["query"] + z["rank"]
            z["load"] += x.opening.iloc[0]
            out.loc[name(k, max(WIDTHS))] = z
    out["allocated"] = out["build"] + out.search
    out.to_csv(RESULTS / "nano_cost.csv")


def main(review):
    sets = []
    details = []
    for task in DOMAINS:
        results, info = group(task, review)
        sets.append(results)
        details.append(info)
    write("nano_qrels", details)
    refs = BASES + tuple(name(k, w) for k in READERS for w in WIDTHS) if review else BASES
    summarize(sets, refs, "nano")
    ledger(review)
    print(sum(x["n"] for x in details), len(sets[0]), "methods", flush=True)


if __name__ == "__main__":
    main("review" in sys.argv)
