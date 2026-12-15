"""Same displayed word budget across narrative tasks. Different from encoder costs."""

import json
import sys

import numpy as np
import pandas as pd

from src.data import OUT
from src.reading_budget import audit, complete_order

from .bridge_topics import root
from .common import bootstrap, hull, write
from .hop_data import titles
from .hop_eval import common, records
from .hop_fit import gather
from .hop_policy import marked, sort
from .topic_rank import results

PRIMARY = 1024
BASE = (
    "bm",
    "tfidf",
    "dense",
    "late",
    "mixed",
    "lex",
    "local",
    "flow",
    "once",
    "scrambled",
    "basic",
)
TOPIC = ("mixed_topic", "mixed_base", "mixed_misplaced", "dense_topic", "lex_topic")
FIELDS = ("full", "fraction", "any", "words", "shown", "empty")


def variants(ids, scores, cost):
    yield "relevance", gather(ids, sort(scores))
    yield "odds_per_word", gather(ids, sort(scores - np.log(cost)))
    probability = -np.logaddexp(0, -scores)
    yield "probability_per_word", gather(ids, sort(probability - np.log(cost)))
    yield "marginal", gather(ids, complete_order(probability, cost, PRIMARY))
    for temp in (0.125, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3):
        yield f"complete_{temp}", gather(ids, complete_order(scores, cost, PRIMARY, temp))


def panels(j, task, neural):
    specified = common(j, task)
    for k in BASE:
        yield k, "control", specified[k]
    x = results(j, task)
    for k in TOPIC:
        yield k, "control", x[k]
    lengths = np.array([len(p.split()) for p in records(j, task)[0]["docs"]])
    for key in ["local", "flow"]:
        with np.load(root(task) / f"pred-{key}-{j}.npz") as f:
            idx, s = f["ids"], f["score"]
        for name, ids in variants(idx, s, lengths[idx]):
            yield f"{key}_{name}", key, ids
    with np.load(root(task) / f"connection-mixed-{j}.npz") as f:
        idx, s = f["ids"], f["topic"]
    keep = sort(s)[:, :32]
    idx, s = gather(idx, keep), gather(s, keep)
    for name, ids in variants(idx, s, lengths[idx]):
        yield f"topic_{name}", "topic", ids[:, :32]
    if neural:
        from .hop_combined import extra, saved

        d = saved(task, j)
        idx = d["ids"]
        proposed = extra(task, j)
        for k in ("ettin_direct", "ettin400_direct", "e32_local_2", "e400_local_2"):
            yield k, "control", proposed[k]
        head = json.loads((OUT / (task + "_review.json")).read_text())["best"]
        yield "best_unpriced", "control", proposed.get(head, specified.get(head))
        for key in (
            "small_all",
            "large_all",
            "both_all",
            "small_bound",
            "large_bound",
            "both_bound",
        ):
            for name, ids in variants(idx, d[key], lengths[idx]):
                yield f"{key}_{name}", key, ids


def report(rows, static, tag, part):
    f = pd.DataFrame(rows)
    g = pd.DataFrame(static)
    test = f[f.cap == PRIMARY]
    main = test.groupby(["family", "method"])[list(FIELDS)].mean().reset_index()
    choices = OUT / (tag + ".json")
    if part == "val":
        heads = {}
        for family, x in main.groupby("family"):
            eligible = x.sort_values(
                ["full", "fraction", "words", "method"], ascending=[False, False, True, True]
            )
            heads[family] = eligible.iloc[0].method
        if tag.endswith("_heavy"):
            candidates = main[
                main.family.isin(
                    (
                        "small_all",
                        "large_all",
                        "both_all",
                        "small_bound",
                        "large_bound",
                        "both_bound",
                    )
                )
            ]
        else:
            candidates = main[main.family != "control"]
        heads["best"] = (
            candidates.sort_values(
                ["full", "fraction", "words", "method"], ascending=[False, False, True, True]
            )
            .iloc[0]
            .method
        )
        choices.write_text(json.dumps(heads, indent=2) + "\n")
    heads = json.loads(choices.read_text())
    tag += "_" + part
    best = heads["best"]
    print(tag, heads, flush=True)
    print(
        main[
            main.method.isin(
                [
                    *heads.values(),
                    "bm",
                    "late",
                    "flow",
                    "mixed",
                    "mixed_topic",
                    "local",
                    "local_complete_1",
                    "flow_complete_1",
                ]
            )
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )
    f[f.cap == PRIMARY].to_csv("results/" + tag + "_books.csv", index=False)
    mean = f.groupby(["method", "family", "cap"])[list(FIELDS)].mean().reset_index()
    mean.to_csv("results/" + tag + ".csv", index=False)
    diffs = []
    for cap, frame in f[f.cap.isin([512, 1024, 2048, 0])].groupby("cap"):
        col = frame.pivot(index="book", columns="method", values="full")
        group = col.index.to_numpy()
        for m in dict.fromkeys([best, "local_complete_1", "flow_complete_1", "topic_complete_1"]):
            for control in dict.fromkeys(
                [
                    "bm",
                    "late",
                    "mixed",
                    "flow",
                    "local",
                    "mixed_topic",
                    "flow_marginal",
                    "flow_odds_per_word",
                    "local_odds_per_word",
                    "topic_marginal",
                    "topic_odds_per_word",
                    *heads.values(),
                    m.rsplit("_complete", 1)[0] + "_relevance",
                    "best_unpriced",
                    "ettin400_direct",
                ]
            ):
                if control == m or control not in col:
                    continue
                a, b = col[m].to_numpy(), col[control].to_numpy()
                delta, lo, hi = bootstrap(a - b, np.where(group == 37, 35, group), n=5000)
                diffs.append(
                    dict(
                        cap=cap,
                        method=m,
                        control=control,
                        books=len(group),
                        score=a.mean(),
                        baseline=b.mean(),
                        diff=delta,
                        lo=lo,
                        hi=hi,
                        wins=int((a > b).sum()),
                        losses=int((a < b).sum()),
                    )
                )
    write(tag + "_diff", diffs)
    # A favorable mixture of any two exposed static list lengths. Price unit is mean words per book.
    static = g.groupby(["method", "k"])[["words", "full", "fraction"]].mean().reset_index()
    static.to_csv("results/" + tag + "_static.csv", index=False)
    summary = []
    for method in dict.fromkeys(
        [best, "local", "flow", "mixed_topic", "bm", "late", *heads.values()]
    ):
        x = test[test.method == method].sort_values("book")
        words = x.words.mean()
        candidates = []
        for key, a in static.groupby("method"):
            value, i, j, p = hull(a.words.to_numpy(), a.full.to_numpy(), words)
            candidates.append((value, key, int(a.iloc[i].k), int(a.iloc[j].k), p))
        for v, key, i, j, p in sorted(candidates, reverse=True):
            if key != max(candidates)[1] and key not in (
                method,
                "bm",
                "flow",
                "local",
                "late",
                "mixed_topic",
            ):
                continue
            u = g[g.method == key].pivot(index="book", columns="k", values="full")
            y = p * u[i] + (1 - p) * u[j]
            assert np.array_equal(u.index.to_numpy(), x.book.to_numpy()) and np.isclose(y.mean(), v)
            delta, lo, hi = bootstrap(
                x.full.to_numpy() - y.to_numpy(), np.where(u.index == 37, 35, u.index), n=5000
            )
            summary.append(
                dict(
                    method=method,
                    words=words,
                    full=x.full.mean(),
                    control=key,
                    first=i,
                    second=j,
                    p=p,
                    baseline=v,
                    diff=delta,
                    lo=lo,
                    hi=hi,
                    highest=int(key == max(candidates)[1]),
                )
            )
    write(tag + "_equal", summary)


def run(task, part, neural=False):
    rows, static = [], []
    for j in titles(part):
        if task == "volume" and j == 37:
            continue
        x, y = records(j, task)
        n_all = len(y["target"])
        mask = np.array([all(y["aligned"][k] for k in row) for row in y["target"]])
        assert len(mask) == n_all and mask.any()
        # Precompute binary flags, without using them to choose any order.
        base = np.arange(len(x["docs"]))
        all_ids = np.broadcast_to(base, (n_all, len(base)))
        bits = marked(x, y, all_ids, j) if len(base) <= 1000 else full_labels(x, y)
        for method, family, ids in panels(j, task, neural):
            assert ids.shape == (n_all, 32) and np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
            lengths = bits["words"][ids] if bits["words"].ndim == 1 else gather(bits["words"], ids)
            flags = gather(bits["hits"], ids)
            hard, soft, (size, frac) = audit(lengths[mask], flags[mask], bits["needed"][mask])
            for cap, d in {0: soft, **hard}.items():
                rows.append(
                    dict(
                        book=j,
                        n=int(mask.sum()),
                        family=family,
                        method=method,
                        cap=cap,
                        **{name: v.mean() for name, v in d.items()},
                    )
                )
            for k in range(33):
                static.append(
                    dict(
                        book=j,
                        method=method,
                        k=k,
                        words=size[:, k].mean(),
                        full=(frac[:, k] == 1).mean(),
                        fraction=frac[:, k].mean(),
                    )
                )
        print(task, part, j, mask.sum(), flush=True)
    tag = task + "_limits" + ("_heavy" if neural else "")
    report(rows, static, tag, part)


def full_labels(x, y):
    length = np.array([len(p.split()) for p in x["docs"]])
    bits = np.zeros((len(y["target"]), len(length)), "u1")
    for row, addresses in enumerate(y["target"]):
        for p, a in enumerate(addresses):
            bits[row, y["aligned"][a]] |= 1 << p
    return dict(words=length, hits=bits, needed=np.array(list(map(len, y["target"]))))


if __name__ == "__main__":
    task = sys.argv[1]
    assert task in ("hop", "volume")
    for part in sys.argv[2:]:
        assert part in ("val", "test", "val2", "test2")
        run(task, part.rstrip("2"), part.endswith("2"))
